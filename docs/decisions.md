# Design decisions

Decisions not covered by [the spec](spec.md), recorded as Section 13 asks. Each
entry says what was chosen and why.

## M0

1. **Config paths are relative to the working directory**, not to the config
   file. The spec's example (`configs/avrugo.yaml` pointing at `data/...`) only
   works that way. The run manifest will record resolved absolute paths.
2. **Boundary classes merge over the defaults.** Section 8 describes changing one
   class (e.g. `canal.barrier: true`), so a user's `classes` entries update the
   default table field by field instead of replacing it. A new class name must
   give a strength. This also guarantees the `artificial` class always exists.
3. **`partition.method` accepts only `greedy`** until METIS and ReCom exist, so a
   config cannot select a partitioner that is not there.
4. **`run.seed` defaults to 0.**
5. **`constraint_id_field: null`** means constraint units are identified by row
   number (to be implemented in M1).
6. **The config is immutable after validation** (pydantic `frozen=True`), so the
   manifest describes exactly what a run used.
7. **Config validation is limited to the rules in Section 8**, plus two checks
   those rules or the pipeline cannot do without: `block_feature_min_class`
   must name a configured class, and `occupancy.source: column` needs
   `occupancy.column`. Other consistency checks wait until the code that
   depends on them exists.

## Open

- Whether `inputs.population_raster: null` with the population-raster model is an
  error or means "fetch WorldPop". Decide when `natseg.data.population` is written.
- What happens when a configured filter's input is missing (`known_sites` with no
  `inputs.known_sites`, `raster` with no `inputs.residential_raster`). Decide in M2.
