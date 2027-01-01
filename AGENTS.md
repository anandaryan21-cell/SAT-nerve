# SAT-nerve project instructions

External datasets, including ESA-ADB and NASA SMAP, are reserved for validation and evaluation.

Ask the user for explicit approval before using any external dataset for training, fine-tuning, fitted calibration, normalization fitting or hyperparameter selection. A source folder named train is still covered by this restriction.

The user has authorized automatic commits and pushes of relevant project updates. Keep dataset binaries and credentials out of Git. Record sources, versions, integrity checks and any incomplete downloads accurately.

Follow docs/open_source_flow.md for every project task. The user requires open-source computational and circuit-design dependencies. Verify source licenses and pin versions for tools, plugins, libraries, IP, memory macros and PDK data. Ask before adopting a required proprietary dependency or substituting the agreed flow. Disclose existing CUDA dependencies and provide an open-source CPU reproduction path. Keep planned flow commands distinct from implemented and verified commands.
