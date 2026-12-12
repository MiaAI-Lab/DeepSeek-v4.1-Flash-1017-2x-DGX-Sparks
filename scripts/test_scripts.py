"""Regression tests for stop.sh, ./start.sh with the prepared marker, and the prepared marker itself (scripts/config.sh).

Stop.sh and marker cases written for the 4-Spark recipe by SvangenStudios (MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold,
pull requests #4 and #5), adapted to this recipe's two ranks.

Offline: no Spark, GPU, Docker or network. Each test copies the scripts into a temporary folder and puts fake `ssh`,
`docker`, `curl` and `getent` first on PATH. The fake ssh runs a worker's command locally with that worker's own HOME
and container list (under the test's folder); the fake docker keeps each Spark's containers as lines in a file.
Run: python3 -m unittest discover -s tests       SCRIPTS_DIR=<a repository copy> tests the scripts there instead.
The scripts need bash 4 or later: BASH4=<path> picks one, else the first bash on PATH (or Homebrew's) that is.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("SCRIPTS_DIR") or Path(__file__).resolve().parent.parent)
COPY = ["stop.sh", "start.sh", "scripts", "model", "zig"]


def find_bash():
    for cand in [os.environ.get("BASH4"), shutil.which("bash"), "/opt/homebrew/bin/bash", "/usr/local/bin/bash"]:
        if not cand or not os.path.exists(cand):
            continue
        out = subprocess.run([cand, "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout.strip()
        if out.isdigit() and int(out) >= 4:
            return cand
    return None


BASH = find_bash()

FAKE_SSH = r"""#!BASH
# fake ssh: ssh [-o opt]... host command...; a host listed in $SIM/unreachable cannot be reached, one in $SIM/flaky
# answers `true` (the reachability probe) and drops every other command
while [[ "$1" == -o ]]; do shift 2; done
host=$1; shift
echo "$host $*" >> "$SIM/ssh.log"
grep -qxF "$host" "$SIM/unreachable" 2>/dev/null && { echo "ssh: connect to host $host: No route to host" >&2; exit 255; }
grep -qxF "$host" "$SIM/flaky" 2>/dev/null && [[ "$*" != true ]] && { echo "Connection to $host closed by remote host." >&2; exit 255; }
mkdir -p "$SIM/home/$host"
# $SIM/env/<host>: variables that Spark's shell has (e.g. MEM_PROC, the /proc it reads its watermarks from)
[[ ! -f "$SIM/env/$host" ]] || { set -a; source "$SIM/env/$host"; set +a; }
SIM_HOST=$host HOME="$SIM/home/$host" exec BASH -c "$*"
"""

FAKE_DOCKER = r"""#!BASH
# fake docker: each Spark's containers are lines in $SIM/hosts/<host>/containers; a container named in
# $SIM/hosts/<host>/stuck cannot be stopped or removed; with $SIM/hosts/<host>/ps_fails `docker ps` fails; with
# $SIM/image the image exists (its identity: "image-ident"); `run -d --name N` adds N
h=${SIM_HOST:-head}; d="$SIM/hosts/$h"; mkdir -p "$d"; touch "$d/containers"
echo "$h docker $*" >> "$SIM/docker.log"
has() { grep -qxF "$1" "$d/containers"; }
stuck() { grep -qxF "$1" "$d/stuck" 2>/dev/null; }
last=${!#}
case "$1" in
  ps) [[ ! -e "$d/ps_fails" ]] || { echo "Cannot connect to the Docker daemon" >&2; exit 1; }; cat "$d/containers" ;;
  inspect) has "$last" || { echo "Error: No such object: $last" >&2; exit 1; }
           [[ "$*" != *State.Running* ]] || echo true ;;
  stop) stuck "$last" && { echo "Error response from daemon: cannot stop container: $last" >&2; exit 1; }; true ;;
  rm) stuck "$last" && { echo "Error response from daemon: cannot remove container: $last" >&2; exit 1; }
      grep -vxF "$last" "$d/containers" > "$d/c.new" || true; mv "$d/c.new" "$d/containers" ;;
  logs) echo "a log line" ;;
  image) [[ -e "$SIM/image" ]] || exit 1; echo image-ident ;;
  run) n=""; prev=""; for a in "$@"; do [[ "$prev" != --name ]] || n=$a; prev=$a; done; echo "$n" >> "$d/containers"; echo container-id ;;
  *) exit 0 ;;
esac
"""

FAKE_CURL = """#!/bin/sh
echo '{"requests_running": 0}'
"""

FAKE_GETENT = """#!/bin/sh
exit 2
"""

# macOS's paste reads stdin only when told "-" (GNU paste, on a Spark, by itself): stop.sh's `paste -sd, <<<...`
FAKE_PASTE = """#!/bin/sh
for a in "$@"; do case "$a" in -*) ;; *) exec /usr/bin/paste "$@" ;; esac; done
exec /usr/bin/paste "$@" -
"""

# (not the recipe's own container name: a sandboxed start.sh must never name a real one, whatever it leaves behind)
NAME = "tf-scripts-test-container"
WORKERS = {"WORKER": "w1"}


@unittest.skipIf(BASH is None, "needs bash 4 or later")
class ScriptTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tf-scripts-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        for name in COPY:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, self.repo / name, ignore=shutil.ignore_patterns("local.sh", "__pycache__"))
            else:
                shutil.copy2(src, self.repo / name)
        self.sim = self.tmp / "sim"
        (self.sim / "hosts").mkdir(parents=True)
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        for name, body in [("ssh", FAKE_SSH), ("docker", FAKE_DOCKER), ("curl", FAKE_CURL), ("getent", FAKE_GETENT)]:
            p = bin_ / name
            p.write_text(body.replace("BASH", BASH))
            p.chmod(0o755)
        if sys.platform == "darwin":
            (bin_ / "paste").write_text(FAKE_PASTE)
            (bin_ / "paste").chmod(0o755)
        # the scripts' #!/usr/bin/env bash: a bash 4 first on PATH
        (bin_ / "bash").symlink_to(BASH)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.env = {
            "PATH": f"{bin_}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(self.home),
            "SIM": str(self.sim),
            "LANG": "C",
            "CONTAINER_NAME": NAME,
            "MEMGUARD_GIB": "0",   # no background watchdog in a sandbox: start.sh would leave it running when the test ends
            **WORKERS,
        }

    def containers(self, host, *names):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "containers").write_text("".join(n + "\n" for n in names))

    def left(self, host):
        f = self.sim / "hosts" / host / "containers"
        return f.read_text().split() if f.exists() else []

    def stuck(self, host):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "stuck").write_text(NAME + "\n")

    def unreachable(self, *hosts):
        (self.sim / "unreachable").write_text("".join(h + "\n" for h in hosts))

    def flaky(self, *hosts):
        (self.sim / "flaky").write_text("".join(h + "\n" for h in hosts))

    def ps_fails(self, host):
        d = self.sim / "hosts" / host
        d.mkdir(parents=True, exist_ok=True)
        (d / "ps_fails").write_text("")

    def run_script(self, args, extra_env=None, timeout=20):
        env = {**self.env, **(extra_env or {})}
        try:
            r = subprocess.run([BASH, *args], cwd=self.repo, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:   # a script that waits for a Spark: its output so far tells where
            out = lambda b: b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
            return 124, f"timed out after {timeout} s\n" + out(e.stdout) + out(e.stderr)
        return r.returncode, r.stdout + r.stderr

    def bash(self, body, extra_env=None):
        """Source config.sh and nodes.sh in the copy, then run body; returns (exit code, output)."""
        script = f"set -euo pipefail\ncd {self.repo}\nsource ./scripts/config.sh\nsource ./scripts/nodes.sh\n{body}\n"
        return self.run_script(["-c", script], extra_env)

    def assertNoTraceback(self, out):
        self.assertNotIn("unbound variable", out)
        self.assertNotIn("syntax error", out)
        self.assertNotIn("command not found", out)


class StopSh(ScriptTest):
    def all_up(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)

    def test_every_rank_stopped_exits_zero(self):
        self.all_up()
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 0, out)
        self.assertIn("its GPU memory is free again", out)
        for h in ["head", "w1"]:
            self.assertEqual(self.left(h), [], h)

    def test_nothing_to_stop_exits_zero(self):
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 0, out)
        self.assertIn("nothing to stop", out)

    def test_worker_that_cannot_be_stopped_fails(self):
        self.all_up()
        self.stuck("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("could not stop rank 1", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [], "rank 0 is still stopped")
        self.assertNoTraceback(out)

    def test_unreachable_worker_fails(self):
        self.all_up()
        self.unreachable("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [])
        self.assertNoTraceback(out)

    def test_unreachable_worker_is_not_nothing_to_stop(self):
        self.unreachable("w1")
        self.containers("w1", NAME)
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertNotIn("nothing to stop", out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNoTraceback(out)

    def test_container_list_failing_on_a_worker_fails(self):
        self.all_up()
        self.ps_fails("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertEqual(self.left("head"), [])
        self.assertNoTraceback(out)

    def test_ssh_dropping_after_the_probe_fails(self):
        self.all_up()
        self.flaky("w1")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 1 was left alone", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("w1"), [NAME])
        self.assertNoTraceback(out)

    def test_container_list_failing_here_fails(self):
        self.all_up()
        self.ps_fails("head")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertIn("rank 0 was left alone", out)
        self.assertNotIn("nothing to stop", out)
        self.assertNotIn("its GPU memory is free again", out)
        self.assertEqual(self.left("head"), [NAME])
        self.assertEqual(self.left("w1"), [])
        self.assertNoTraceback(out)

    def test_container_list_failing_here_alone_is_not_nothing_to_stop(self):
        self.containers("head", NAME)
        self.ps_fails("head")
        code, out = self.run_script(["stop.sh"])
        self.assertEqual(code, 1, out)
        self.assertNotIn("nothing to stop", out)
        self.assertEqual(self.left("head"), [NAME])

    def test_dry_run_stops_nothing(self):
        self.all_up()
        code, out = self.run_script(["stop.sh"], {"DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertIn("nothing is stopped", out)
        for h in ["head", "w1"]:
            self.assertEqual(self.left(h), [NAME], h)

    def test_dry_run_with_a_spark_it_cannot_list_fails(self):
        for case, setup in [("docker ps fails", lambda: self.ps_fails("w1")), ("unreachable", lambda: self.unreachable("w1"))]:
            with self.subTest(case=case):
                self.setUp()
                self.all_up()
                setup()
                code, out = self.run_script(["stop.sh"], {"DRY_RUN": "1"})
                self.assertEqual(code, 1, out)
                self.assertIn("nothing is stopped", out)
                for h in ["head", "w1"]:
                    self.assertEqual(self.left(h), [NAME], h)


class StartSandbox(ScriptTest):
    """./start.sh with only what needs a Spark replaced: the links (detect_links), flock, ss, free, hostname, curl's
    answers (the server ready, the smoke test's reply) and scripts/prepare.sh (it records that it ran)."""
    FAKES = {
        "flock": "#!/bin/sh\nexit 0\n",
        "ss": "#!/bin/sh\nexit 0\n",
        "free": "#!/bin/sh\necho 'Mem: 128 1 1 0 0 120'\n",
        "hostname": "#!/bin/sh\necho 10.0.0.1\n",
        "curl": "#!/bin/sh\ncase \"$*\" in *completions*) echo '{\"choices\": [{\"message\": {\"content\": \"OK\"}}], \"usage\": {\"completion_tokens\": 1}}' ;; "
                "*) echo '{\"requests_running\": 0}' ;; esac\n",
    }

    def setUp(self):
        super().setUp()
        bin_ = self.tmp / "bin"
        for name, body in self.FAKES.items():
            (bin_ / name).write_text(body)
            (bin_ / name).chmod(0o755)
        nodes = self.repo / "scripts" / "nodes.sh"
        nodes.write_text(nodes.read_text() + """
detect_links() {
  MASTER_ADDR=127.0.0.1
  NODE_DEV=(fake fake); NODE_HCAS=(fake fake); NODE_GID=(0 0); LINK_HEAD_ADDR=(127.0.0.1 127.0.0.1)
}
""")
        # the serve-flag check reads the image's capabilities: nothing to read here
        (self.repo / "scripts" / "zig_flags.py").write_text("import sys\nsys.stdin.read()\n")
        (self.repo / "scripts" / "prepare.sh").write_text("#!/usr/bin/env bash\necho prepared >> \"$SIM/events\"\n")
        (self.sim / "image").write_text("")
        self.env["MIN_AVAIL_GIB"] = "0"   # the memory check reads this machine's /proc/meminfo

    def launched(self):
        log = (self.sim / "docker.log").read_text() if (self.sim / "docker.log").exists() else ""
        return [l.split()[0] for l in log.splitlines() if " docker run -d " in l]

    def prepared(self):
        return (self.sim / "events").exists()


class StartRestart(StartSandbox):
    def test_loop_guard_is_opt_in_and_retains_history_policy(self):
        for enabled in ("0", "1"):
            with self.subTest(enabled=enabled):
                code, out = self.run_script(["start.sh", "restart"], {"LOOP_GUARD": enabled, "DROP_REASONING_HISTORY": "0"})
                self.assertEqual(code, 0, out)
                log = (self.sim / "docker.log").read_text()
                head = [line for line in log.splitlines() if line.startswith("head docker run -d ")][-1]
                self.assertEqual("--loop-guard" in head.split(), enabled == "1")
                self.assertNotIn("--drop-reasoning-history", head)
                self.assertNotIn("--loop-guard-stop", head)
        code, out = self.run_script(["start.sh"], {"LOOP_GUARD": "bad"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("LOOP_GUARD is 0 or 1", out)

    def test_restart_starts_every_rank(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertEqual(code, 0, out)
        self.assertEqual(sorted(self.launched()), ["head", "w1"], out)
        self.assertIn("is now LIVE", out)

    def test_graphs_with_a_pool_off_the_4096_grid_warns(self):
        # issues #65 and #63: a round's context bucket is capped at the pool, so a pool off the 4,096 grid gives the
        # indexer's _index_score a tile count the kit has no captured variant for (MissingTritonVariant)
        for context, warned in [("400000", True), ("500000", True), ("524288", False), ("262144", False)]:
            with self.subTest(context=context):
                code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "CONTEXT": context})
                self.assertEqual(code, 0, out)
                self.assertEqual("not a multiple of 4096" in out, warned, out)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "CONTEXT": "524288", "POOL": "1050000"})
        self.assertEqual(code, 0, out)
        self.assertIn("the pool (POOL=1050000) is not a multiple of 4096", out)
        self.assertIn("past 1048576 positions", out)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "CONTEXT": "400000", "GRAPHS": "0"})
        self.assertEqual(code, 0, out)
        self.assertNotIn("not a multiple of 4096", out)

    def test_restart_stops_when_a_rank_cannot_be_stopped(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        self.stuck("w1")
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("could not stop rank 1", out)
        self.assertEqual(self.launched(), [], out)
        self.assertNotIn("is now LIVE", out)

    def test_restart_stops_when_a_worker_cannot_be_checked(self):
        for h in ["head", "w1"]:
            self.containers(h, NAME)
        self.ps_fails("w1")
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertNotEqual(code, 0, out)
        self.assertEqual(self.launched(), [], out)

    def test_template_that_cannot_be_hashed_starts_nothing(self):
        # no marker yet, or an empty one: a failed hash must not read as "Ready" and start the ranks
        (self.repo / "model" / "chat_template.jinja").unlink()
        state = self.home / ".local/state/dsv41-tensorfold"
        for marker in [None, ""]:
            with self.subTest(marker=marker):
                if marker is not None:
                    state.mkdir(parents=True, exist_ok=True)
                    (state / "prepared").write_text(marker)
                code, out = self.run_script(["start.sh"])
                self.assertNotEqual(code, 0, out)
                self.assertNotIn("Ready:", out)
                self.assertIn("chat_template", out)
                self.assertEqual(self.launched(), [], out)
                self.assertFalse(self.prepared(), out)

    def test_old_marker_runs_prepare_once(self):
        state = self.home / ".local/state/dsv41-tensorfold"
        state.mkdir(parents=True)
        (state / "prepared").write_text("model=old image=old kit=old\n")
        code, out = self.run_script(["start.sh"])
        self.assertEqual(code, 0, out)
        self.assertTrue(self.prepared(), out)
        self.assertIn("Not ready yet", out)


class Watermarks(StartSandbox):
    """Issue #143: a vm.min_free_kbytes raised for another recipe (5 GiB here) makes MemAvailable read ~7.5 GiB short, so
    the MIN_AVAIL_GIB check, the engine's load reserve and memguard misread the Spark. start.sh reads each Spark's zone
    watermarks (scripts/memavail.sh mem_watermarks, from MEM_PROC instead of /proc here) and warns, naming the sysctl."""
    STOCK = (45165, [("DMA", 61, 235, 409), ("Normal", 11229, 42928, 74627), ("Movable", 32, 32, 32)])
    RAISED = (5242880, [("DMA", 7270, 9087, 10905), ("Normal", 1303450, 1629312, 1955175), ("Movable", 32, 32, 32)])

    def proc(self, host, which):
        d = self.sim / "proc" / host
        (d / "sys" / "vm").mkdir(parents=True, exist_ok=True)
        min_free, zones = which
        (d / "sys" / "vm" / "min_free_kbytes").write_text(f"{min_free}\n")
        (d / "sys" / "vm" / "watermark_scale_factor").write_text("10\n")
        (d / "meminfo").write_text("MemTotal:       127597204 kB\nMemFree:        2960664 kB\nMemAvailable:   7328596 kB\n")
        (d / "zoneinfo").write_text("".join(
            f"Node 0, zone {name:>8}\n  pages free     10\n        min      {lo}\n        low      {mid}\n        high     {hi}\n"
            f"  pagesets\n    cpu: 0\n              count:    100\n              high:     4000000\n" for name, lo, mid, hi in zones))
        if host == "head":
            self.env["MEM_PROC"] = str(d)
        else:
            (self.sim / "env").mkdir(exist_ok=True)
            (self.sim / "env" / host).write_text(f"MEM_PROC={d}\n")

    def warned(self, out):
        return [l for l in out.splitlines() if "vm.min_free_kbytes is" in l]

    def test_raised_min_free_kbytes_warns_for_that_spark(self):
        for head, worker in [(self.RAISED, self.STOCK), (self.STOCK, self.RAISED), (self.RAISED, self.RAISED)]:
            with self.subTest(head=head[0], worker=worker[0]):
                self.proc("head", head)
                self.proc("w1", worker)
                code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
                self.assertEqual(code, 0, out)   # a warning: it still starts
                self.assertNoTraceback(out)
                lines = self.warned(out)
                self.assertEqual(len(lines), [head, worker].count(self.RAISED), out)
                self.assertEqual(any("this Spark: vm.min_free_kbytes is 5242880 kB (5.0 GiB)" in l for l in lines), head is self.RAISED, out)
                self.assertEqual(any("w1: vm.min_free_kbytes is 5242880 kB" in l for l in lines), worker is self.RAISED, out)
                for l in lines:
                    self.assertIn("high watermarks hold back 7.5 GiB", l)
                    self.assertIn("sudo sysctl -w vm.min_free_kbytes=45183", l)
                    self.assertIn("/etc/sysctl.d/", l)
                    self.assertIn("issue #143", l)
                self.assertIn("is now LIVE", out)

    def test_stock_watermarks_say_nothing(self):
        self.proc("head", self.STOCK)
        self.proc("w1", self.STOCK)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0"})
        self.assertEqual(code, 0, out)
        self.assertEqual(self.warned(out), [], out)

    def test_watermark_warn_gib_zero_turns_it_off_and_a_bad_value_refuses(self):
        self.proc("head", self.RAISED)
        self.proc("w1", self.RAISED)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "WATERMARK_WARN_GIB": "0"})
        self.assertEqual(code, 0, out)
        self.assertEqual(self.warned(out), [], out)
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "WATERMARK_WARN_GIB": "8"})
        self.assertEqual(self.warned(out), [], out)   # 7.5 GiB is under an 8 GiB threshold
        before = len(self.launched())
        code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "WATERMARK_WARN_GIB": "lots"})
        self.assertNotEqual(code, 0, out)
        self.assertIn("WATERMARK_WARN_GIB is a number of GiB", out)
        self.assertEqual(len(self.launched()), before, out)

    def test_dry_run_warns_too(self):
        self.proc("head", self.STOCK)
        self.proc("w1", self.RAISED)
        code, out = self.run_script(["start.sh"], {"PREPARE": "0", "DRY_RUN": "1"})
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.warned(out)), 1, out)
        self.assertIn("w1: vm.min_free_kbytes is 5242880 kB", out)
        self.assertEqual(self.launched(), [], out)

    def test_memory_refusal_names_the_watermarks(self):
        # the check reads this machine's /proc/meminfo: no machine has 100000 GiB, so it refuses on this Spark
        for which, named in [(self.RAISED, True), (self.STOCK, False)]:
            with self.subTest(min_free=which[0]):
                self.proc("head", which)
                self.proc("w1", self.STOCK)
                code, out = self.run_script(["start.sh", "restart"], {"PREPARE": "0", "MIN_AVAIL_GIB": "100000", "MIN_AVAIL_WAIT_S": "0"})
                self.assertNotEqual(code, 0, out)
                self.assertIn("memory available here", out)
                self.assertEqual("its kernel watermarks are raised" in out, named, out)
                self.assertEqual(self.launched(), [], out)


class PreparedState(ScriptTest):
    BODY = 'image_ident() { echo image-ident; }\nprepared_state'

    def state(self, extra=None):
        code, out = self.bash(self.BODY, extra)
        self.assertEqual(code, 0, out)
        self.assertNoTraceback(out)
        return out.strip()

    def assertChanges(self, extra=None, edit=None):
        before = self.state()
        if edit:
            edit()
        after = self.state(extra)
        self.assertNotEqual(before, after, f"the marker did not change: {after}")

    def test_same_settings_same_marker(self):
        self.assertEqual(self.state(), self.state())

    def test_hf_cache_changes_marker(self):
        self.assertChanges({"HF_CACHE": str(self.tmp / "other-hf")})

    def test_nfs_path_changes_marker(self):
        self.assertChanges({"NFS_PATH": "/other"})

    def test_nfs_volume_changes_marker(self):
        self.assertChanges({"NFS_VOLUME": "other-volume"})

    def test_each_nfs_server_changes_marker(self):
        for var in ["NFS_SERVER", "NFS_SERVER2"]:
            with self.subTest(var=var):
                self.assertChanges({var: "10.9.9.9"})

    def test_chat_template_changes_marker(self):
        tpl = self.repo / "model" / "chat_template.jinja"
        self.assertChanges(edit=lambda: tpl.write_text(tpl.read_text() + "\n{# changed #}\n"))

    def test_same_length_template_change_changes_marker(self):
        tpl = self.repo / "model" / "chat_template.jinja"
        def edit():
            t = tpl.read_text()
            i = next(k for k, ch in enumerate(t) if ch.isalpha())
            tpl.write_text(t[:i] + ("X" if t[i] != "X" else "Y") + t[i + 1:])
        self.assertChanges(edit=edit)

    def test_spaces_in_paths_count(self):
        a = self.state({"HF_CACHE": "/data/hf cache"})
        b = self.state({"HF_CACHE": "/data/hfcache"})
        self.assertNotEqual(a, b)

    def test_no_two_settings_give_the_same_marker(self):
        # a field's value holding the next field's text must not shift it into that field
        pairs = [
            ({"HF_CACHE": "/a nfs=vol:/b", "NFS_PATH": "/c", "NFS_VOLUME": "vol"},
             {"HF_CACHE": "/a", "NFS_PATH": "/b nfs=vol:/c", "NFS_VOLUME": "vol"}),
            ({"HF_CACHE": "/a nfs_path=/b", "NFS_PATH": "/c"}, {"HF_CACHE": "/a", "NFS_PATH": "/b nfs_path=/c"}),
        ]
        for a, b in pairs:
            with self.subTest(a=a, b=b):
                self.assertNotEqual(self.state(a), self.state(b))

    def test_template_that_cannot_be_hashed_fails(self):
        (self.repo / "model" / "chat_template.jinja").unlink()
        code, out = self.bash(self.BODY)
        self.assertNotEqual(code, 0, out)
        self.assertIn("chat_template", out)

    def test_marker_does_not_depend_on_the_locale(self):
        a = self.state({"HF_CACHE": "/data/\u00e5", "LC_ALL": "C"})
        b = self.state({"HF_CACHE": "/data/\u00e5", "LC_ALL": "en_US.UTF-8"})
        self.assertEqual(a, b)

    def test_writing_the_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        body = 'image_ident() { echo image-ident; }\nmkdir -p "$STATE_DIR"\nwrite_prepared_marker'
        code, out = self.bash(body)
        self.assertEqual(code, 0, out)
        self.assertEqual(marker.read_text().strip(), self.state())

    def test_failed_hash_keeps_the_previous_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        marker.parent.mkdir(parents=True)
        marker.write_text("model=valid-before\n")
        (self.repo / "model" / "chat_template.jinja").unlink()
        code, out = self.bash('image_ident() { echo image-ident; }\nwrite_prepared_marker')
        self.assertNotEqual(code, 0, out)
        self.assertEqual(marker.read_text(), "model=valid-before\n")
        self.assertFalse(marker.with_name("prepared.new").exists(), out)

    def test_failed_rename_keeps_the_previous_marker(self):
        marker = self.home / ".local/state/dsv41-tensorfold/prepared"
        marker.parent.mkdir(parents=True)
        marker.write_text("model=valid-before\n")
        fake = self.tmp / "bin" / "mv"
        fake.write_text("#!/bin/sh\necho 'mv: cannot move' >&2\nexit 1\n")
        fake.chmod(0o755)
        code, out = self.bash('image_ident() { echo image-ident; }\nwrite_prepared_marker')
        self.assertNotEqual(code, 0, out)
        self.assertEqual(marker.read_text(), "model=valid-before\n")

    def test_existing_fields_still_change_marker(self):
        for var, value in [("ABLIT", "1"), ("WORKER_ENGRAM_DIR", "/other/engram"), ("WORKER_CACHE_DIR", "/other/cache"), ("WORKER2", "w9")]:
            with self.subTest(var=var):
                self.assertChanges({var: value})


if __name__ == "__main__":
    unittest.main()
