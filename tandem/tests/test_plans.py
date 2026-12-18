"""Plan tests with fake hardware (no GPU, no files needed). Run: python3 -m unittest discover -s tests -v"""
import importlib.util, io, contextlib, json, os, unittest
spec = importlib.util.spec_from_file_location("tr", os.path.join(os.path.dirname(__file__), "..", "..", "tandem-run.py"))
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)

PROFILES = {
    "i5-4090-64": dict(gpu="RTX 4090", vram_gib=24, cores=6, ram_gib=64, pcie_gen=4),
    "i5-5070ti-32": dict(gpu="RTX 5070 Ti", vram_gib=16, cores=6, ram_gib=32, pcie_gen=5, cc="12.0"),
    "i9-4090-128": dict(gpu="RTX 4090", vram_gib=24, cores=10, ram_gib=128, pcie_gen=3),
    "5955wx-256": dict(gpu="RTX 6000 Ada", vram_gib=48, cores=16, ram_gib=256, pcie_gen=4),
    "laptop-3050": dict(gpu="RTX 3050 Laptop", vram_gib=4, cores=12, ram_gib=32, pcie_gen=4),
    "pc-16": dict(gpu="RTX 4090", vram_gib=24, cores=6, ram_gib=16, pcie_gen=4),
}

def plan(model, prof, extra=(), full=False):
    a = tr.parse_args(["--model", model, "--dry-run", "--server-bin", "/x/llama-server",
                       "--fake-hw", json.dumps(PROFILES[prof]), *extra])
    hw, m = tr.make_plan(a)
    p = tr.choose_flags(hw, m, a)
    return (" ".join(p.args), p.env, p) if full else (" ".join(p.args), p.env)

class T(unittest.TestCase):
    # tandem-server mode: the server adds the tuning flags; the launcher passes model, draft, calibrated count, options
    def test_tserver_qwen38(self):
        a = tr.parse_args(["--model", "qwen3.8", "--dry-run", "--server-bin", "/x/tandem-server", "--fake-hw", json.dumps(PROFILES["i5-4090-64"])])
        hw, m = tr.make_plan(a); p = tr.choose_flags(hw, m, a)
        s = " ".join(p.args)
        self.assertIn("-md ", s); self.assertNotIn("-cmoe", s); self.assertNotIn("--spec-draft-n-max", s); self.assertEqual(p.draft_n, 3)
        self.assertTrue(any("larger than RAM" in n for n in p.notes))
        p = tr.choose_flags(hw, m, a, calib={"draft_n": 4, "date": "x"})
        self.assertIn("--spec-draft-n-max 4", " ".join(p.args))
    def test_tserver_laptop_and_nodraft(self):
        a = tr.parse_args(["--model", "qwen4", "--dry-run", "--server-bin", "/x/tandem-server", "--fake-hw", json.dumps(PROFILES["laptop-3050"])])
        hw, m = tr.make_plan(a); s = " ".join(tr.choose_flags(hw, m, a).args)
        self.assertIn("--spec-type none", s); self.assertNotIn("-md", s); self.assertNotIn("-c ", s)
        a = tr.parse_args(["--model", "gpt-oss-120b", "--no-draft", "--ctx", "8192", "--dry-run", "--server-bin", "/x/tandem-server", "--fake-hw", json.dumps(PROFILES["i9-4090-128"])])
        hw, m = tr.make_plan(a); s = " ".join(tr.choose_flags(hw, m, a).args)
        self.assertIn("--spec-type none", s); self.assertIn("-c 8192", s)
    def test_qwen4_16gb(self):
        s, e = plan("qwen4", "i5-5070ti-32")
        self.assertIn("UD-Q4_K_XL", s); self.assertIn("--spec-draft-n-max 3", s); self.assertIn("-c 16384", s)
        self.assertNotIn("-ub 256", s); self.assertEqual(e["LLAMA_MTP_DRAFT_VOCAB"], "100000")
    def test_qwen4_laptop(self):
        s, e, p = plan("qwen4-35b", "laptop-3050", full=True)
        self.assertIn("-c 8192", s); self.assertIn("-ub 256", s); self.assertIn("--cache-ram 0", s)
        self.assertNotIn("draft-mtp", s); self.assertNotIn("token_embd", s); self.assertNotIn("LLAMA_MTP_DRAFT_VOCAB", e)
    def test_qwen4_laptop_ctx_given(self):
        s, _ = plan("qwen4", "laptop-3050", ["--ctx", "20480"])
        self.assertIn("-c 20480", s); self.assertIn("-ub 256", s)
    def test_qwen4_laptop_head_forced(self):
        s, _ = plan("qwen4", "laptop-3050", ["--draft", "/x/head.gguf"])
        self.assertIn("draft-mtp", s)
    def test_qwen4_iq4xs_entry(self):
        s, _ = plan("qwen4-35b-iq4xs", "i5-4090-64")
        self.assertIn("UD-IQ4_XS", s)
    def test_qwen_consumer(self):
        s, e = plan("qwen3.8", "i5-4090-64")
        self.assertIn("--spec-draft-n-max 3", s); self.assertNotIn("-lm none", s)
        self.assertIn("--cache-ram 0", s); self.assertEqual(e["LLAMA_MTP_DRAFT_VOCAB"], "100000")
    def test_qwen_32gb(self):
        s, e = plan("qwen3.8", "i5-5070ti-32")
        self.assertIn("--cache-ram 0", s); self.assertNotIn("-lm none", s)
    def test_qwen_i9(self):
        s, _ = plan("qwen3.8", "i9-4090-128")
        self.assertIn("-lm none", s); self.assertIn("--spec-draft-n-max 3", s); self.assertNotIn("--cache-ram", s)
    def test_qwen_workstation(self):
        s, _ = plan("qwen3.8", "5955wx-256")
        self.assertIn("--spec-draft-n-max 4", s); self.assertIn("-lm none", s)
    def test_qwen_16gb_pc(self):
        s, _ = plan("qwen3.8", "pc-16")
        self.assertIn("--cache-ram 0", s); self.assertNotIn("-lm none", s)
    def test_gptoss_eagle_cores(self):
        self.assertNotIn("eagle3", plan("gpt-oss-120b", "i5-4090-64")[0])
        self.assertIn("draft-eagle3", plan("gpt-oss-120b", "i9-4090-128")[0])
        self.assertIn("--spec-draft-n-max 4", plan("gpt-oss-120b", "5955wx-256")[0])
    def test_fast_flag(self):
        self.assertEqual(plan("qwen3.8", "i9-4090-128", ["--fast"])[1]["LLAMA_MOE_TAIL_SKIP"], "7")
        self.assertNotIn("LLAMA_MOE_TAIL_SKIP", plan("qwen3.8", "i9-4090-128")[1])
    def test_dry_run_prints(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            tr.main(["--model", "qwen3.8", "--dry-run", "--fake-hw", json.dumps(PROFILES["pc-16"])])
        self.assertIn("== Command ==", buf.getvalue())
    def test_generic_unknown_file(self):
        p = os.path.join(os.path.dirname(__file__), "fake-model.gguf"); f = open(p, "wb"); f.write(b"junk"); f.truncate(40 << 30); f.close()  # sparse 40 GiB
        try:
            s, _ = plan(p, "i9-4090-128")
            self.assertIn("-cmoe", s); self.assertNotIn("--spec-type", s)
        finally: os.remove(p)

    def test_ram_tiers(self):
        # 16 GiB PC, 78 GiB model: loud warning only on an old build; always the 0.6x warning
        _, e, p = plan("qwen3.8", "pc-16", ["--fake-build", "old"], full=True)
        _, e, p = plan("qwen3.8", "pc-16", ["--fake-build", "new"], full=True)
        self.assertFalse(any("predates" in w for w in p.warnings)); self.assertTrue(any("streamed from the SSD" in w for w in p.warnings))
        # 64 GiB PC with the 78 GiB model: plain note, no warning, on a new build
        _, e, p = plan("qwen3.8", "i5-4090-64", ["--fake-build", "new"], full=True)
        self.assertEqual(p.warnings, []); self.assertTrue(any("larger than RAM" in n for n in p.notes))
    def test_env_overrides_only_old_builds(self):
        prof = dict(PROFILES["5955wx-256"], ram_cgroup_gib=48)
        for b, want in (("new", False), ("old", True), ("unknown", True)):
            a = tr.parse_args(["--model", "qwen3.8", "--dry-run", "--server-bin", "/x/llama-server", "--fake-hw", json.dumps(prof), "--fake-build", b])
            hw, m = tr.make_plan(a); p = tr.choose_flags(hw, m, a)
            self.assertEqual("LLAMA_MOE_PIN_EXPS" in p.env, want, b)

    def test_old_kernel_note(self):
        for kern, want in (("5.15.0-198-generic", True), ("6.8.0", False)):
            a = tr.parse_args(["--model", "qwen3.8", "--dry-run", "--server-bin", "/x/llama-server", "--fake-hw", json.dumps(dict(PROFILES["i5-4090-64"], kernel=kern))])
            hw, m = tr.make_plan(a); p = tr.choose_flags(hw, m, a)
            self.assertEqual(any("older kernels" in n for n in p.notes), want, kern)

    def test_eagle_n_by_vram(self):
        self.assertIn("--spec-draft-n-max 3", plan("gpt-oss-120b", "i9-4090-128")[0])
        self.assertIn("--spec-draft-n-max 4", plan("gpt-oss-120b", "5955wx-256")[0])

    def _calib(self, speeds, calibrate):
        """Run tr.calibrate with a fake server; speeds: {n: tok/s}. Returns (result, list of n tried)."""
        a = tr.parse_args(["--model", "gpt-oss-120b", "--dry-run", "--fake-hw", json.dumps(PROFILES["i9-4090-128"]), "--fake-build", "new"] + (["--calibrate"] if calibrate else []))
        hw, m = tr.make_plan(a); pl = tr.choose_flags(hw, m, a)
        tried = []
        class P:
            pid = 0
            def poll(self): return None
        orig = (tr.start_server, tr.wait_ready, tr.measure, tr.stop_group, tr.CACHE_DIR)
        cur = {}
        def start(argv, env, log): cur["n"] = int(argv[argv.index("--spec-draft-n-max") + 1]); tried.append(cur["n"]); return P()
        tr.start_server, tr.wait_ready, tr.stop_group = start, (lambda p, port, timeout=0: True), (lambda p: None)
        tr.measure = lambda port, n=200: speeds[cur["n"]]
        tr.CACHE_DIR = "/tmp/tandem-test-cache"
        try:
            res = tr.calibrate(hw, m, a, pl, lambda p: (["llama-server", *p.args], {}))
        finally:
            tr.start_server, tr.wait_ready, tr.measure, tr.stop_group, tr.CACHE_DIR = orig
        return res, tried

    def test_calibration_n_minus_1_only_with_flag(self):
        speeds = {2: 100, 3: 95, 4: 90}      # rule n=3 (24 GB card): n+1 loses, n-1 wins by > 2%
        res, tried = self._calib(speeds, calibrate=False)
        self.assertEqual(tried, [3, 4]); self.assertEqual(res["draft_n"], 3)
        res, tried = self._calib(speeds, calibrate=True)
        self.assertEqual(tried, [3, 4, 2]); self.assertEqual(res["draft_n"], 2)
    def test_calibration_climbs(self):
        res, tried = self._calib({3: 100, 4: 105, 5: 112}, calibrate=False)
        self.assertEqual(tried, [3, 4, 5]); self.assertEqual(res["draft_n"], 5)
    # the GGUF's own MTP layer (Qwen4): used when its weights are the updated ones or unknown; the head when outdated or absent
    def _gguf(self, d, name, nextn, enorm):
        import struct
        def st(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
        kv = [("general.architecture", 8, st("qwen4exp")), ("general.alignment", 4, struct.pack("<I", 32))]
        if nextn:
            kv.append(("qwen4exp.nextn_predict_layers", 4, struct.pack("<I", nextn)))
        tens = [("blk.0.attn_norm.weight", b"\0" * 16)] + ([("blk.1.nextn.enorm.weight", enorm)] if enorm else [])
        h = b"GGUF" + struct.pack("<IQQ", 3, len(tens), len(kv))
        h += b"".join(st(k) + struct.pack("<I", t) + v for k, t, v in kv)
        off, data = 0, b""
        for n, b in tens:
            h += st(n) + struct.pack("<I", 1) + struct.pack("<Q", len(b) // 4) + struct.pack("<IQ", 0, off)
            data += b + b"\0" * (-len(b) % 32); off = len(data)
        path = os.path.join(d, name)
        with open(path, "wb") as f:
            f.write(h + b"\0" * (-len(h) % 32) + data)
        return path
    def test_mtp_fingerprint_parser(self):
        import tempfile
        enorm = os.urandom(64)
        with tempfile.TemporaryDirectory() as d:
            fnv = 0xcbf29ce484222325
            for b in enorm:
                fnv = ((fnv ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
            self.assertEqual(tr.gguf_mtp_fp(self._gguf(d, "a.gguf", 1, enorm)), (1, f"{fnv:016x}"))
            self.assertEqual(tr.gguf_mtp_fp(self._gguf(d, "b.gguf", 0, None)), (0, None))
    def test_qwen4_mtp_layer_in_gguf(self):   # the separate head always wins; --draft gguf uses the model's own layer
        import tempfile
        e = tr.REGISTRY["qwen4-35b"]
        real = tr.gguf_mtp_fp
        try:
            for fp, state in [(e["mtp_fp_current"], "current"), (next(iter(e["mtp_fp_stale"])), "stale"), ("0123456789abcdef", "unknown"), (None, None)]:
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, "Qwen4-35B-A3B-UD-Q4_K_XL.gguf"); open(path, "wb").close()
                    tr.gguf_mtp_fp = lambda p, fp=fp: (1 if fp else 0, fp)
                    s, _, p = plan("qwen4", "i5-5070ti-32", ["--model-path", path, "--models-dir", d], full=True)
                    self.assertIn("--spec-type draft-mtp -md ", s, fp)            # default: the head, whatever the GGUF has
                    a = tr.parse_args(["--model", "qwen4", "--model-path", path, "--models-dir", d, "--dry-run",
                                       "--server-bin", "/x/llama-server", "--fake-hw", json.dumps(PROFILES["i5-5070ti-32"])])
                    _, m = tr.make_plan(a)
                    self.assertTrue(any(x[0] == "draft" for x in m.missing), fp)     # offered for download with the model
                    argv = ["--model", "qwen4", "--model-path", path, "--models-dir", d, "--dry-run", "--draft", "gguf",
                            "--server-bin", "/x/llama-server", "--fake-hw", json.dumps(PROFILES["i5-5070ti-32"])]
                    if state is None:
                        with self.assertRaises(SystemExit):
                            tr.make_plan(tr.parse_args(argv))
                        continue
                    _, m = tr.make_plan(tr.parse_args(argv))
                    self.assertEqual(m.embedded_mtp, state, fp)
                    self.assertFalse(any(x[0] == "draft" for x in m.missing), fp)
                    s, _, p = plan("qwen4", "i5-5070ti-32", ["--model-path", path, "--models-dir", d, "--draft", "gguf"], full=True)
                    self.assertIn("--spec-type draft-mtp", s, fp)
                    self.assertNotIn("-md ", s, fp)
        finally:
            tr.gguf_mtp_fp = real
    def test_qwen4_mtp_layer_laptop_off(self):   # under 6 GB no drafts by default (the GGUF's layer included); --draft gguf asks for it
        real = tr.gguf_mtp_fp
        try:
            tr.gguf_mtp_fp = lambda p: (1, tr.REGISTRY["qwen4-35b"]["mtp_fp_current"])
            s, _ = plan("qwen4", "laptop-3050", ["--model-path", __file__])
            self.assertNotIn("draft-mtp", s)
            s, _ = plan("qwen4", "laptop-3050", ["--model-path", __file__, "--draft", "gguf"])
            self.assertIn("--spec-type draft-mtp", s)
            self.assertNotIn("-md ", s)
        finally:
            tr.gguf_mtp_fp = real

if __name__ == "__main__": unittest.main()
