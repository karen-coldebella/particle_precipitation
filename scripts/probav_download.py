#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probav_download.py
==================
Acha os arquivos diários PROBA-V/EPT L1d e baixa do portal da ESA os que faltam.

Onde ficam os dados (separados por ano e mês; as pastas são criadas sozinhas):
    <DATA_ROOT>/probaV2015/probaV201507/PROBAV_EPT_20150701_L1d.dat.gz

De onde vêm: portal ESA Space Weather (https://swe.ssa.esa.int/space-radiation),
contribuição do Center for Space Radiations (UCLouvain/CSR). Precisa de conta.

Primeira vez (uma vez só por computador): guarda o login da ESA no chaveiro do
sistema (Keychain no macOS; no Windows, Gerenciador de Credenciais, com
`pip install keyring`). A senha nunca fica no código.
    python probav_download.py --login
No Linux (JACI) nada é guardado: o login é pedido no terminal a cada download.
A pasta dos dados vem da variável PROBAV_DATA_ROOT (veja jaci/env.sh).

Baixar direto pelo terminal:
    python probav_download.py 2015-07                    # mês inteiro
    python probav_download.py 2015-06-20 2015-07-05      # período (inclui os dois dias)

Nos outros scripts:
    from probav_download import get_file
    path = get_file(day)        # acha ou baixa; None se não houver arquivo

Publicações com estes dados devem agradecer ao UCL/CSR e ao ESA Space Safety Programme.
"""
import argparse
import calendar
import gzip
import os
import re
import subprocess
import sys
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

# ---- configuração ----
SITE = "https://sso-csr-ucl-ac-be.content.swe.s2p.esa.int/"   # servidor dos dados (UCLouvain/CSR)
SSO = "https://sso.s2p.esa.int"                               # login da ESA
KEYCHAIN_SERVICE = "ESA Space Weather (PROBA-V)"              # nome do item no chaveiro
TIMEOUT = (15, 120)          # segundos: conexão, leitura
TRIES = 3
FINAL_AFTER_DAYS = 2         # dias mais recentes que isso ainda podem estar incompletos no site

# pasta antiga (scripts/PROBAV_EPT/AAAAMM): continua valendo para leitura
LEGACY_DIR = Path(__file__).resolve().parent / "PROBAV_EPT"


class LoginError(RuntimeError):
    pass


# =============================================================================
# PASTAS E ARQUIVOS
# =============================================================================
def data_root():
    """Pasta .../data/probaV deste computador (PROBAV_DATA_ROOT, se definida, tem prioridade)."""
    if os.environ.get("PROBAV_DATA_ROOT"):
        return Path(os.environ["PROBAV_DATA_ROOT"])
    if sys.platform == "win32":
        return Path("C:/Users/karen/Programas/particle_precipitation/data/probaV")
    if sys.platform != "darwin":
        raise FileNotFoundError("defina a pasta dos dados em PROBAV_DATA_ROOT (na JACI: source jaci/env.sh)")
    # o "*" evita escrever o e-mail da conta no código
    drive = list((Path.home() / "Library" / "CloudStorage").glob(
        "GoogleDrive-*/Meu Drive/ParticlePrecipitation-Results/data"))
    if len(drive) != 1:
        raise FileNotFoundError(
            f"Esperava 1 pasta de dados no Google Drive, encontrei {len(drive)}. "
            "O Google Drive está aberto?")
    return drive[0] / "probaV"


def file_name(day):
    return f"PROBAV_EPT_{day:%Y%m%d}_L1d.dat"


def month_dir(day):
    return data_root() / f"probaV{day:%Y}" / f"probaV{day:%Y%m}"


def find_file(day, legacy=True):
    """Arquivo do dia já salvo neste computador (.dat.gz ou .dat), ou None."""
    def look_in(folder):
        for ext in (".gz", ""):                 # .gz primeiro: é ~10x menor
            p = folder / (file_name(day) + ext)
            if p.exists() and p.stat().st_size > 0:
                return p
        return None
    return (legacy and look_in(LEGACY_DIR / f"{day:%Y%m}")) or look_in(month_dir(day))


# =============================================================================
# LOGIN
# =============================================================================
_typed = None      # login digitado no Linux: só na memória, para renovar a sessão sem perguntar de novo


def read_credentials():
    """(e-mail, senha) guardados no chaveiro, ou None. No Linux, pergunta no terminal."""
    if sys.platform == "darwin":
        find = ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE]
        info = subprocess.run(find, capture_output=True, text=True)
        secret = subprocess.run(find + ["-w"], capture_output=True, text=True)
        user = re.search(r'"acct"<blob>="(.*)"', info.stdout)
        if secret.returncode or not user:
            return None
        return user.group(1), secret.stdout.rstrip("\n")
    if sys.platform != "win32":
        global _typed
        if _typed is None and sys.stdin.isatty():       # dentro de um job não há quem digite
            import getpass
            user = input("E-mail da conta ESA Space Weather: ").strip()
            _typed = user, getpass.getpass("Senha (não aparece e não fica guardada): ")
        return _typed
    import keyring
    cred = keyring.get_credential(KEYCHAIN_SERVICE, None)
    return (cred.username, cred.password) if cred else None


def save_credentials():
    """Pergunta o login no terminal e guarda no chaveiro (no Linux, não guarda)."""
    if sys.platform not in ("darwin", "win32"):
        return
    user = input("E-mail da conta ESA Space Weather: ").strip()
    if sys.platform == "darwin":
        subprocess.run(["security", "delete-generic-password", "-s", KEYCHAIN_SERVICE],
                       capture_output=True)
        # "-w" sem valor: o próprio macOS pede a senha (não aparece na tela nem no histórico)
        print("Digite a senha duas vezes (ela não aparece enquanto você digita):")
        subprocess.run(["security", "add-generic-password", "-s", KEYCHAIN_SERVICE,
                        "-a", user, "-w"], check=True)
    else:
        import getpass
        import keyring
        keyring.set_password(KEYCHAIN_SERVICE, user, getpass.getpass("Senha: "))


class _LoginForm(HTMLParser):
    """Pega o formulário que tem o campo de senha e a mensagem de erro, se houver."""

    def __init__(self, page):
        super().__init__()
        self.action, self.fields, self.error = None, {}, ""
        self._form, self._inputs, self._in_error = None, {}, False
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "form":
            self._form, self._inputs = a.get("action") or "", {}
        elif tag == "input" and self._form is not None and a.get("name"):
            self._inputs[a["name"]] = a.get("value") or ""
            if a.get("type") == "password":
                self.action, self.fields = self._form, self._inputs
        if "input-error" in (a.get("id") or "") or "feedback-text" in (a.get("class") or ""):
            self._in_error = True

    def handle_endtag(self, tag):
        if tag == "form":
            self._form = None
        self._in_error = False

    def handle_data(self, data):
        if self._in_error:
            self.error += data.strip()


def _origin(url):
    return "{0.scheme}://{0.netloc}".format(urlsplit(url))


def login():
    """Sessão já autenticada no servidor dos dados."""
    cred = read_credentials()
    if cred is None:
        raise LoginError("login da ESA não configurado neste computador. No Mac ou Windows, rode uma "
                         "vez: python probav_download.py --login. No Linux, baixe pelo terminal, "
                         "não dentro de um job.")
    s = requests.Session()
    r = s.get(SITE + "index.php", timeout=TIMEOUT)
    r.raise_for_status()
    if _origin(r.url) != _origin(SITE):
        form = _LoginForm(r.text)
        action = urljoin(r.url, form.action or "")
        # a senha só é enviada para o servidor de login da ESA
        if form.action is None or _origin(r.url) != SSO or _origin(action) != SSO:
            raise LoginError(f"página de login inesperada em {_origin(r.url)}; senha não enviada.")
        r = s.post(action, data={**form.fields, "username": cred[0], "password": cred[1]},
                   timeout=TIMEOUT)
        if _origin(r.url) != _origin(SITE):
            why = _LoginForm(r.text).error or f"resposta {r.status_code}"
            raise LoginError(f"a ESA recusou o login ({why}). Entre uma vez pelo navegador em "
                             "https://swe.ssa.esa.int e depois refaça: "
                             "python probav_download.py --login")
    return s


_session = None
_login_problem = None      # depois de uma falha não tenta de novo (evita bloquear a conta)


def _get_session():
    global _session, _login_problem
    if _login_problem:
        raise LoginError(_login_problem)
    if _session is None:
        try:
            _session = login()
        except LoginError as err:
            _login_problem = str(err)
            raise
    return _session


# =============================================================================
# DOWNLOAD
# =============================================================================
def download_day(day):
    """Baixa o L1d de `day` para a pasta do mês. Devolve o caminho, ou None se não existir no site."""
    global _session
    name = file_name(day) + ".gz"
    if f"{day:%Y%m%d}" > f"{datetime.now(timezone.utc) - timedelta(days=FINAL_AFTER_DAYS):%Y%m%d}":
        print(f"  {day:%Y-%m-%d}: muito recente, o arquivo do site ainda pode estar incompleto")
        return None
    url = f"{SITE}r109_111/ascii/{day:%Y%m}/{name}"
    problem = ""
    for attempt in range(1, TRIES + 1):
        try:
            with _get_session().get(url, timeout=TIMEOUT) as r:
                if _origin(r.url) != _origin(SITE):          # a sessão expirou
                    _session, problem = None, "sessão expirada"
                    continue
                if r.status_code == 404:
                    print(f"  {day:%Y-%m-%d}: não existe no site")
                    return None
                r.raise_for_status()
                blob = r.content
            if b"e-fl-00" not in gzip.decompress(blob)[:20000]:      # também confere o CRC
                raise ValueError("o conteúdo não é um arquivo L1d")
        except (requests.RequestException, OSError, EOFError, ValueError) as err:
            problem = f"{type(err).__name__}: {err}"
            print(f"  {day:%Y-%m-%d}: tentativa {attempt}/{TRIES} falhou ({problem})")
            if attempt < TRIES:
                time.sleep(5 * attempt)
            continue
        dest = month_dir(day) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(name + ".part")
        tmp.write_bytes(blob)
        os.replace(tmp, dest)                   # só aparece com o nome final quando completo
        print(f"  {day:%Y-%m-%d}: baixado ({len(blob) / 1e6:.1f} MB) -> {dest.parent.name}/{name}")
        return dest
    raise RuntimeError(f"download falhou: {problem}")


def get_file(day, download=True):
    """
    Caminho do L1d de `day` (date ou datetime). Se não estiver salvo, baixa.
    Sem arquivo, avisa o motivo e devolve None.
    """
    path = find_file(day)
    if path is None and download:
        try:
            path = download_day(day)
        except (RuntimeError, requests.RequestException, ImportError) as err:
            warnings.warn(f"{day:%Y-%m-%d}: {err}")
            return None
    if path is None:
        warnings.warn(f"{day:%Y-%m-%d}: sem arquivo PROBA-V/EPT L1d.")
    return path


# =============================================================================
# TERMINAL
# =============================================================================
def parse_period(args):
    """['2015-07'] ou ['2015-06-20', '2015-07-05'] -> primeiro e último dia."""
    days = []
    for i, a in enumerate(args):
        p = [int(x) for x in a.split("-")]
        if len(p) == 2:                          # mês: começa no dia 1, termina no último
            last = calendar.monthrange(*p)[1]
            days += [date(*p, 1), date(*p, last)] if len(args) == 1 else [date(*p, last if i else 1)]
        else:
            days.append(date(*p))
    return days[0], days[-1]


def main():
    ap = argparse.ArgumentParser(description="Baixa os arquivos PROBA-V/EPT L1d que faltam")
    ap.add_argument("period", nargs="*", help="AAAA-MM, AAAA-MM-DD, ou dois deles (início e fim)")
    ap.add_argument("--login", action="store_true", help="guardar o login da ESA no chaveiro")
    a = ap.parse_args()
    if not a.login and len(a.period) not in (1, 2):
        ap.print_help()
        return 1
    if a.login:
        save_credentials()
        try:
            _get_session()
        except (LoginError, requests.RequestException) as err:
            print(f"Login guardado, mas o teste falhou: {err}")
            return 1
        print("Login testado: OK" if sys.platform == "linux" else "Login guardado e testado: OK")
    if not a.period:
        return 0

    try:
        day, last = parse_period(a.period)
    except (ValueError, TypeError):
        ap.error("use AAAA-MM ou AAAA-MM-DD, por exemplo: 2015-07")
    if last < day:
        ap.error("o fim do período é antes do início")
    print(f"PROBA-V/EPT L1d, {day} a {last} -> {data_root()}")
    have = new = 0
    missing = []
    while day <= last:
        if find_file(day, legacy=False):
            have += 1
        else:
            try:
                ok = download_day(day) is not None
            except LoginError as err:
                print(f"Parei: {err}")
                return 1
            except (RuntimeError, requests.RequestException) as err:
                print(f"  {day}: {err}")
                ok = False
            new += ok
            if not ok:
                missing.append(str(day))
        day += timedelta(days=1)
    print(f"{have} já estavam salvos, {new} baixados, {len(missing)} faltando"
          + (": " + ", ".join(missing) if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
