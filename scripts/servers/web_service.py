"""The web page (scripts/web.py) as a systemd service of the user, for "bin/bun-engine web install". No root needed.

What it starts keeps running: KillMode=process, so that a restart of the page (an update, a crash) does not end the models started from it, and
OOMPolicy=continue, so that a model that runs out of memory does not take the page with it. It takes over the PATH and the settings of the shell
in which it was installed, because the models are started with them.
"""
import os
import re
import shutil
import socket
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UNIT = "bun-engine-web.service"
# what the shell has set and a server started from the page needs; no keys
SETTINGS = ("PATH", "LD_LIBRARY_PATH", "CUDA_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CARDS", "Q4_HOST", "RUSTING_DIR", "STRATA_DIR", "MUSE_MODEL",
            "DFLASH_MODEL", "SHARE_DIR", "HF_HOME", "HF_TOKEN_PATH", "XDG_CACHE_HOME", "BUN_ENGINE_STATE", "BUN_ENGINE_POOLS", "BUN_ENGINE_LAUNCH", "SSL_CERT_FILE", "NIX_SSL_CERT_FILE", "NIX_PATH", "LANG")
TEXT = """# made by "bun-engine web install"; to change it, run that again
[Unit]
Description=bun-engine: the web page
StartLimitIntervalSec=0

[Service]
{settings}
WorkingDirectory={root}
ExecStart={command}
Restart=always
RestartSec=3
KillMode=process
OOMPolicy=continue
LimitMEMLOCK=infinity

[Install]
WantedBy=default.target
"""


def die(message):
    sys.exit("bun-engine: " + message)


def file():
    return (os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")) + "/systemd/user/" + UNIT


def word(text):
    """one word of a unit file"""
    if "\n" in text:
        die("a line break in %r: that cannot go into a service" % text[:60])
    return '"%s"' % text.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")


def unit(state, port, lan):
    state = os.path.abspath(state)
    command = [sys.executable, ROOT + "/scripts/web.py", "--port", str(port), "--key-file", state + "/web.key", "--state", state + "/web.json"] + (["--lan"] if lan else [])
    return TEXT.format(settings="\n".join("Environment=" + word("%s=%s" % (k, os.environ[k])) for k in SETTINGS if os.environ.get(k)),
                       root=ROOT.replace("%", "%%"), command=" ".join(word(x).replace("$", "$$") for x in command))


def installed(state):
    """{"port", "lan"} of the service that belongs to this folder's state, or None"""
    try:
        with open(file()) as f:
            text = f.read()
    except OSError:
        return None
    line = next((x for x in text.splitlines() if x.startswith("ExecStart=")), "")
    if word(os.path.abspath(state) + "/web.json").replace("$", "$$") not in line:
        return None
    return {"port": int(re.search(r'"--port" "(\d+)"', line)[1]), "lan": '"--lan"' in line}


def systemctl(*args, fails=True):
    env = dict(os.environ)
    if not env.get("XDG_RUNTIME_DIR") and os.path.isdir("/run/user/%d" % os.getuid()):  # after "su", for example
        env["XDG_RUNTIME_DIR"] = "/run/user/%d" % os.getuid()
    try:
        r = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        die("systemctl --user: %s" % e)
    if r.returncode and fails:
        die("systemctl --user %s: %s" % (" ".join(args), (r.stderr or r.stdout).strip()))
    return r


def usable():
    if os.getuid() == 0 and os.environ.get("SUDO_USER"):
        die("run this as your own user, not with sudo: the service is your user's, and the models start with its files")
    if not shutil.which("systemctl"):
        die("no systemd here (a container?). By hand: bun-engine web")
    r = systemctl("show-environment", fails=False)
    if r.returncode:
        die("the systemd of your user does not answer (%s). Log in as this user, on the PC or through ssh, and try again" % (r.stderr.strip() or "no message"))
    try:
        with open(file()) as f:
            other = re.search(r'"([^"]*)/scripts/web\.py"', f.read())
    except OSError:
        return
    if other and other[1] != ROOT:
        die("the service belongs to the copy of bun-engine in %s. First there: bun-engine web uninstall" % other[1])


def keep_nix_paths(state):
    """NixOS: what the service uses out of /nix/store must not be collected as garbage when the shell is closed"""
    roots = os.path.abspath(state) + "/web-nix"
    shutil.rmtree(roots, ignore_errors=True)
    values = [os.path.realpath(sys.executable), sys.executable] + [os.environ.get(k, "") for k in SETTINGS]
    found = sorted({m for v in values for m in re.findall(r"/nix/store/[^/:\s]+", v)})
    if not found or not shutil.which("nix-store"):
        return 0
    os.makedirs(roots)
    kept = 0
    for i, path in enumerate(found):
        kept += subprocess.run(["nix-store", "--realise", path, "--add-root", "%s/%d" % (roots, i), "--indirect"], capture_output=True).returncode == 0
    return kept


def install(state, port, lan, say):
    text = unit(state, port, lan)
    os.makedirs(os.path.dirname(file()), exist_ok=True)
    kept = keep_nix_paths(state)
    if kept:
        say("nix     : %d packages of this shell are kept for the service" % kept)
    with open(file(), "w") as f:
        f.write(text)
    say("written : %s" % file())
    systemctl("daemon-reload")
    systemctl("enable", UNIT)
    systemctl("restart", UNIT)


def start(state):
    systemctl("start", UNIT)


def stop():
    systemctl("stop", UNIT)


def uninstall(state):
    systemctl("disable", "--now", UNIT, fails=False)
    os.remove(file())
    systemctl("daemon-reload", fails=False)
    shutil.rmtree(os.path.abspath(state) + "/web-nix", ignore_errors=True)


def log(lines):
    try:
        return subprocess.run(["journalctl", "--user", "-u", UNIT, "-n", str(lines), "--no-pager", "-o", "cat"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def show_log(lines, follow):
    try:
        return subprocess.call(["journalctl", "--user", "-u", UNIT, "-q", "-n", str(lines), "--no-pager"] + (["-f"] if follow else []))
    except KeyboardInterrupt:
        return 0


def user():
    import getpass
    return getpass.getuser()


def without_login():
    """whether the services of this user run without a login ("lingering"); turns it on if that needs no password"""
    mark = (os.environ.get("BUN_ENGINE_LINGER") or "/var/lib/systemd/linger") + "/" + user()
    if not os.path.exists(mark) and shutil.which("loginctl"):
        subprocess.run(["loginctl", "--no-ask-password", "enable-linger"], capture_output=True, timeout=30)
    return os.path.exists(mark)


def notes(port, lan):
    nixos = os.path.exists("/etc/NIXOS")
    found = []
    if not without_login():
        found.append("it starts when you log in. Already when the PC starts: sudo loginctl enable-linger %s" % user())
    if nixos:  # before 25.11 every rebuild puts lingering back to what the configuration says
        found.append("NixOS: so that a rebuild does not take the start without a login away, in configuration.nix: users.users.%s.linger = true;" % user())
        if not os.environ.get("IN_NIX_SHELL"):
            found.append("installed outside of nix-shell: models started from the page may miss CUDA. Then once more inside \"nix-shell shell-rusting.nix\"")
    if lan:
        found.append("the PC's firewall has to let port %d in: %s" % (port, "networking.firewall.allowedTCPPorts = [ %d ];" % port if nixos
                                                                         else "for example sudo ufw allow from 192.168.0.0/16 to any port %d proto tcp" % port))
        found.append("the address stays the same if your router always gives this PC the same one (a fixed address, a DHCP reservation)"
                     + ("; the name with .local does in any case" if announced() else ""))
        found.append("the link starts and stops servers on this PC and is not encrypted: only in your own network, or through a VPN")
    else:
        found.append("only this PC can open it. For the phone, too: bun-engine web install --lan")
    return found


def announced():
    """whether Avahi tells the network this PC's name with .local"""
    return os.path.exists("/run/avahi-daemon/socket")


def addresses(port):
    """how other devices reach this PC: its address in the network, and its name"""
    found = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # sends nothing; says which address would be used
            found.append(s.getsockname()[0])
    except OSError:
        pass
    name = socket.gethostname().split(".")[0].lower()
    return ["http://%s:%d" % (x, port) for x in found + ([name + ".local"] if name and announced() else []) if not x.startswith("127.")] or ["http://127.0.0.1:%d" % port]


# ---- the link as a QR code for the phone's camera: always version 5 with error correction L (37 x 37, up to 106 bytes), mask 0

def qr_modules(text):
    data = text.encode()
    if len(data) > 106:
        return None
    n = 37
    bits = "0100" + format(len(data), "08b") + "".join(format(b, "08b") for b in data) + "0000"
    bits += "0" * (-len(bits) % 8)
    words = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)][:108]
    words += [(0xEC, 0x11)[i % 2] for i in range(108 - len(words))]
    # Reed-Solomon: 26 check words over GF(256)
    power, log_of = [1] * 512, [0] * 256
    for i in range(1, 512):
        power[i] = power[i - 1] << 1 ^ (0x11D if power[i - 1] & 128 else 0)
    for i in range(255):
        log_of[power[i]] = i

    def times(a, b):
        return power[log_of[a] + log_of[b]] if a and b else 0
    generator = [1]
    for i in range(26):
        generator = [(generator[j] if j < len(generator) else 0) ^ (times(generator[j - 1], power[i]) if j else 0) for j in range(len(generator) + 1)]
    rest = words + [0] * 26
    for i in range(108):
        for j, g in enumerate(generator):
            if j:
                rest[i + j] ^= times(g, rest[i])
    stream = "".join(format(w, "08b") for w in words + rest[108:]) + "0" * 7

    grid = [[None] * n for _ in range(n)]
    for top, left in ((0, 0), (0, n - 7), (n - 7, 0)):  # the three corners with their white border
        for y in range(-1, 8):
            for x in range(-1, 8):
                if 0 <= top + y < n and 0 <= left + x < n:
                    grid[top + y][left + x] = max(abs(y - 3), abs(x - 3)) in (0, 1, 3)
    for y in range(-2, 3):
        for x in range(-2, 3):
            grid[30 + y][30 + x] = max(abs(y), abs(x)) != 1
    for i in range(8, n - 8):
        grid[6][i] = grid[i][6] = i % 2 == 0
    form = 0b111011111000100  # level L, mask 0
    for i in range(15):
        bit = bool(form >> (14 - i) & 1)
        y, x = [(8, i if i < 6 else i + 1)][0] if i < 8 else (7 if i == 8 else 14 - i, 8)
        grid[y][x] = bit
        if i < 7:
            grid[n - 1 - i][8] = bit
        else:
            grid[8][n - 15 + i] = bit
    grid[n - 8][8] = True

    at, up = 0, True
    for right in (x for x in range(n - 1, 0, -2)):
        right -= right <= 6  # the column of the timing pattern is left out
        for y in (range(n - 1, -1, -1) if up else range(n)):
            for x in (right, right - 1):
                if grid[y][x] is None:
                    grid[y][x] = (stream[at] == "1") != ((x + y) % 2 == 0)
                    at += 1
        up = not up
    return grid


def qr(text):
    """for a dark or a light terminal: black on white, two rows in one line"""
    grid = qr_modules(text)
    if grid is None:
        return ""
    n, edge = len(grid), 2
    dark = lambda y, x: 0 <= y < n and 0 <= x < n and grid[y][x]
    lines = []
    for y in range(-edge, n + edge, 2):
        lines.append("\033[30;107m" + "".join(" ▄▀█"[2 * bool(dark(y, x)) + bool(dark(y + 1, x))] for x in range(-edge, n + edge)) + "\033[0m")
    return "\n".join(lines)
