EXP-049: shadow grid with Delta ("0.1x1,0.1x1d,0.1x8d,0.2x1,0.2x1d,0.2x8d,0.05x8d,0.3x1"). The run itself completed
(6/6, 0 errors, server.log has the sweep), but scripts/run_bench.sh was edited while the run was in progress (bash
reads scripts incrementally) and the final provenance step failed ("unexpected EOF"). provenance.json was written
afterwards by scripts/provenance.py: commit = the working tree at that time (f0ce8cc + uncommitted SPA Delta/groups
changes), image = hermes:v5spa built 16:4x KST from that tree.
