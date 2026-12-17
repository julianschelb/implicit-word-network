# CHANGELOG

<!-- version list -->

## v0.2.0 (2026-12-17)

### Bug Fixes

- Keep torch below 2.16 so the GLiNER extractor still loads
  ([`9876b27`](https://github.com/julianschelb/implicit-word-network/commit/9876b2751bf9d3a63bfaff538d4089696310e8f8))

- Save plot_network figures drawn into an axes of a subfigure
  ([`4c4f0e5`](https://github.com/julianschelb/implicit-word-network/commit/4c4f0e53e40f939297ad9d7d497151c2d8fb1d9e))

### Chores

- Move the community files from benchmarks/ to the repository root
  ([`31ef037`](https://github.com/julianschelb/implicit-word-network/commit/31ef037bb3bdaf074abe46d1c6783c9faf82bcd7))

### Continuous Integration

- Add monthly grouped dependabot updates for pip and GitHub Actions
  ([`a994067`](https://github.com/julianschelb/implicit-word-network/commit/a9940672c36f55457dd332d83527d416e2f71d30))

- Allow publishing the currently tagged version from the Release workflow
  ([`7ffa305`](https://github.com/julianschelb/implicit-word-network/commit/7ffa305a5d9efedeaefd68c391f6498e6a99fa57))

- Pin ruff-action to v4.1.0, which has no floating v4 tag
  ([`6031eb1`](https://github.com/julianschelb/implicit-word-network/commit/6031eb1561545951273b09445fa061c5bb687f65))

- Run the real-model integration tests weekly and on dependency changes
  ([`f3b8956`](https://github.com/julianschelb/implicit-word-network/commit/f3b89563cbc8afb28edd15ebc307abebe8900929))

- Type-check with matplotlib installed so mypy also checks plot_network
  ([`e216587`](https://github.com/julianschelb/implicit-word-network/commit/e2165876f219777b63c9ba735a12cc0ab050eda3))

- Update the GitHub Actions, ruff 0.17 and the pre-commit hooks
  ([`ae83764`](https://github.com/julianschelb/implicit-word-network/commit/ae83764fb13fe5fb87e1bef04c042a3f2aebb5a9))

### Documentation

- Describe the PyPI deployment approval step
  ([`1102f60`](https://github.com/julianschelb/implicit-word-network/commit/1102f609e21ed47c7f7e27f0797e83ff445d3f81))

- Use absolute links in the README so the figure and links work on PyPI
  ([`fd21452`](https://github.com/julianschelb/implicit-word-network/commit/fd214524cb27a8243d53775b8590db002a8434c4))

### Features

- Require Python 3.11 or newer and support Python 3.14
  ([`966691e`](https://github.com/julianschelb/implicit-word-network/commit/966691e825a5e3c2397b63a1d4de2eedddb2eb37))

- Support pandas 3 and sentence-transformers 6
  ([`56a7470`](https://github.com/julianschelb/implicit-word-network/commit/56a747047d156412f0ad9fc2db88c079b6361e95))

### Refactoring

- **viz**: Redesign plot_network defaults and the documentation figure
  ([`e21796a`](https://github.com/julianschelb/implicit-word-network/commit/e21796a3449e1cbf85561c568242798748d88576))

### Testing

- Compare incrementally built weights with a float tolerance
  ([`5a84879`](https://github.com/julianschelb/implicit-word-network/commit/5a84879efa802eb8919feb0f034a33dde1a92b0f))

- Cover bulk accessors, chunked iteration, caches and spaCy max_length
  ([`04e9a16`](https://github.com/julianschelb/implicit-word-network/commit/04e9a16cbf819ecc32942b8753bf2ad05e1f93cd))


## v0.1.0 (2026-09-28)

Complete rewrite of the package as a typed, modular library.

### Features

- New high-level API: `Corpus` / `Document` ingestion, pluggable entity
  extractors, `ImplicitNetwork` container and `ImplicitNetworkPipeline`.
- `BaseEntityExtractor` interface with three implementations:
  `SpacyEntityExtractor`, `GLiNEREntityExtractor` (zero-shot, GLiNER v2.5
  checkpoints) and the offline `GazetteerEntityExtractor`.
- Pluggable sentence segmentation (`RegexSegmenter`, `SpacySegmenter`).
- Vectorised network construction: entity–entity weights are computed with a
  sparse triple product `Ω = Sᵀ K S` and can be updated incrementally with
  `ImplicitNetwork.add_documents`.
- Instance-level cooccurrences and contexts on demand (`cooccurrences`,
  `contexts`), plus the eager `all_cooccurrences` table.
- Contextual implicit entity networks: `ContextualEdgeClusterer` with a
  NumPy DBSCAN, pooled/batched context embedding and pluggable embedders
  (`BagOfWordsEmbedder`, `SentenceTransformerEmbedder`).
- Export to NetworkX, JSON, edge lists, pandas and GraphML/GEXF; persistence
  with `save` / `load`.
- Command-line interface `implicit-word-network build|summary`.
- `plot_network` with a colour-vision-safe categorical palette, legend,
  weight-scaled edges, halo labels with overlap avoidance and component
  filtering.
- Configurable decay functions (`exponential`, `constant`, `inverse`,
  `linear`, custom via `register_decay`).
- LOAD importance weights (`load_weight`, `load_weight_matrix`,
  `neighbors(weighting="load")`) and the EVELIN query model
  (`rank_entities`, `rank_sentences`, `rank_documents`).
- Bulk accessors `edge_table`, `cooccurrence_table`, `iter_cooccurrences`,
  `iter_entities`; `SpacyEntityExtractor(max_length=...)` for long documents.

### Performance

- Append-only columns with geometric growth and lazily compacted sparse
  accumulators: incremental updates are amortised O(1) per row.
- Entity → mention index, cached node/sentence objects, partial sort for
  `top_k` edges and GC-free bulk construction of result objects.
- About 1.4 M tokens/s network construction on a laptop core and a 25×
  speed-up over the 0.0.x `buildGraph` on 300 documents (see the
  performance page of the documentation).

### Validation

- Property-based tests compare all node and edge classes, weights, LOAD
  weights and rankings with a literal implementation of the published
  definitions and with the original 0.0.x implementation
  (`tests/test_reference_model.py`).

### Breaking changes

- The legacy camelCase functions (`readDocuments`, `parseDocuments`,
  `createCorpMat`, `buildGraph`, `clusterEdges`, `convertToNetworkX`,
  `plotNetwork`) were removed. See the migration notes in the documentation.
- `scikit-learn`, `matplotlib` and `networkx_viewer` are no longer required
  dependencies; `matplotlib` is available through the `viz` extra.

### Tooling

- `pyproject.toml` with `poetry-core` build backend and optional extras
  (`spacy`, `gliner`, `embeddings`, `viz`, `pandas`, `all`, `test`, `docs`,
  `dev`).
- Ruff, mypy, pytest (+hypothesis) and pre-commit configuration.
- GitHub Actions: CI (lint, type check, tests on Python 3.10–3.13, build),
  MkDocs Material documentation deployed to GitHub Pages, and PyPI releases
  via Trusted Publishing on version tags.

## v0.0.x

Original research prototype used by [ECCE](https://doi.org/10.1145/3487553.3524237).
