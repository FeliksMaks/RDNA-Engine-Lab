"""Adapt only a build copy of the Maya CLI. Refuse mismatched source."""
from pathlib import Path
import sys
src, out = map(Path, sys.argv[1:])
def emit(name, edits):
    data = (src / name).read_text()
    for before, after in edits:
        if data.count(before) != 1:
            raise SystemExit(f"unexpected Maya source in {name}: {before}")
        data = data.replace(before, after)
    dest = out / name
    if not dest.exists() or dest.read_text() != data:
        dest.write_text(data)

# Mixed taps sample B_CUR after hc_mix. Only residual taps need the
# unnormalized boundary between blocks.
emit("q4_dev_forward.cpp", [
    ("!capturing && f.tap_layers.empty() &&",
     "!capturing && (f.tap_mixed || f.tap_layers.empty()) &&"),
    ("if (can_fuse_next_norm) {\n                for (size_t k",
     "if (can_fuse_next_norm && !f.tap_mixed) {\n                for (size_t k"),
    ("if (fuse_next) {\n                    for (size_t k",
     "if (fuse_next && !f.tap_mixed) {\n                    for (size_t k"),
])
emit("q4_main.cpp", [
    ('if (a.dflash2 && (!a.ids_mode || a.serve || a.parts_check', '''const bool hip_serve = a.serve && a.dflash2 && a.backend == "hip" && !a.dflash_tree &&
        std::getenv("MAYA_DFLASH_HIP") && std::string(std::getenv("MAYA_DFLASH_HIP")) == "1";
    if (a.dflash2 && ((!hip_serve && (!a.ids_mode || a.serve)) || a.parts_check'''),
    ('if (a.serve && a.parallel > 1 && (a.drafting', '''if (hip_serve) {
        dc.window = a.draft_window ? a.draft_window : 4;
        dc.why = "BF16 HIP DFlash2, greedy single slot";
    } else if (a.serve && a.parallel > 1 && (a.drafting'''),
    ('say(std::string("drafting: ") + dc.name() + " - " + dc.why);',
     'say(std::string("drafting: ") + (hip_serve ? "dflash2" : dc.name()) + " - " + dc.why);'),
    ('so.no_reuse         = no_reuse;', '''so.no_reuse         = no_reuse || hip_serve;
    std::unique_ptr<q4::drafter> df2;
    if (hip_serve) {
        try {
            df2 = q4::hip_drafter(*m, a.draft_model);
            if (!be->dflash_taps()) return fail("DFlash2 needs HC taps", 1);
            so.trained = df2.get();
            so.spec = "dflash2";
        } catch (const std::exception &e) { return fail(e.what(),1); }
    }'''),
    ('keep_on   = env_i64(', 'keep_on   = !hip_serve && env_i64('),
    ('#include "q4_dflash_drafter.h"', '''#include "q4_dflash_drafter.h"
namespace q4 { std::unique_ptr<drafter> hip_drafter(const model &, const std::string &); }'''),
    ('std::unique_ptr<q4::dflash_drafter> draft;', 'std::unique_ptr<q4::drafter> draft;'),
    ('draft.reset(new q4::dflash_drafter(*m, a.draft_model, threads, a.dflash_tree));',
     '''if (const char *hip = std::getenv("MAYA_DFLASH_HIP"); hip && std::string(hip) == "1") {
                    if (a.backend != "hip" || a.dflash_tree) return fail("HIP DFlash2 requires linear HIP verification", 2);
                    draft = q4::hip_drafter(*m, a.draft_model);
                } else draft.reset(new q4::dflash_drafter(*m, a.draft_model, threads, a.dflash_tree));'''),
])
emit("q4_serve.h",[('draft_params         draft;', '''draft_params         draft;
    drafter *trained = nullptr;''')])
emit("q4_serve.cpp",[
    ('r.draft.lookup = r.draft.lookup && opt.draft.lookup;', '''r.draft.lookup = r.draft.lookup && opt.draft.lookup;
        if (why.empty() && opt.trained && (r.geni || r.sp.temperature > 0 || r.draft.window > 8))
            why = "HIP DFlash2 requires greedy text and spec <= 8";'''),
    ('                    ds.draft        = r.draft;', '''                    ds.draft        = r.draft;
                    if (opt.trained && ds.draft.window > 1) {
                        ds.more.push_back(opt.trained);
                        ds.draft.n_min = ds.draft.window-1;
                    }'''),
    ('const bool drafted = r.draft.on() && (opt.draft.mtp || opt.draft.lookup);',
     'const bool drafted = opt.trained || (r.draft.on() && (opt.draft.mtp || opt.draft.lookup));'),
])
