# SAT-nerve open-source implementation flow

User-approved project workflow, recorded 2 January 2027. Apply it to model experiments, numerical conversion, hardware implementation, verification and result reproduction.

## Toolchain

| Stage | Agreed software and deliverables |
| --- | --- |
| Model experiments | Python, PyTorch and NumPy; explicit dataset split, seeds, checkpoints, metrics and hashes |
| Numerical implementation | Python/NumPy fixed-point reference; documented precision, scaling, rounding, saturation and nonlinear approximations |
| Circuit description | SystemVerilog RTL and explicit interfaces, clock/reset behaviour and memory organisation |
| RTL verification | Verilator and cocotb; comparison with the fixed-point reference and fault-injection checks |
| Logic synthesis | Yosys; mapped netlist, cell counts, area and timing constraints |
| Physical implementation | OpenROAD-flow-scripts with OpenROAD; floorplan, placement, clock tree, routing and final layout |
| Timing and extraction | OpenSTA and OpenRCX in the pinned flow; timing corners, constraints and parasitics |
| Layout review and physical verification | KLayout and the appropriate IHP PDK decks; GDS, DRC and LVS reports |
| Technology and libraries | Pinned IHP Open PDK, initially SG13G2; standard cells, I/O cells, usable SRAM macros and physical views |
| Reproduction | Git, Make and a pinned open-source Linux/container environment, with sources and dependency locks |

Retain this flow as the default. Verify compatibility of the pinned versions with a small trial circuit before adopting them for the full chip. The fabrication process must be checked against the selected MPW run, including any SG13CMOS5L requirement. Verify tool/library availability before assuming the same platform configuration supports another process.

## Checks for every project task

1. Confirm that every newly introduced computational, design, verification or build dependency has an open-source license. Record its source repository, license and exact version or commit. Review required plugins, libraries, IP blocks, memory macros and rule decks as well as the main executable. Free access alone is insufficient evidence of an open-source license.
2. Use the agreed tools for their listed stages. Discuss a required substitution or proprietary dependency with the user before adopting it. Preserve the existing creative and development interface while making the reproducible computation explicit.
3. Pin package versions, tool commits, PDK commit, cell/memory-library versions, configuration, seeds, numerical formats and dataset hashes. Capture the actual environment used for each claim.
4. Save commands, logs, machine-readable metrics and checksums. Document failed checks, numerical differences and platform-dependent behaviour. Clearly identify planned commands and flow stages that have not been implemented.
5. Keep baseline and proposed model source files separate. Preserve both versions' configuration and checkpoints for comparisons. Raw dataset binaries and secrets stay outside Git.
6. Keep ESA-ADB and NASA SMAP reserved for external validation. Obtain explicit user approval before training, fine-tuning, fitted calibration, normalization fitting or hyperparameter selection using either dataset.

## Training environment qualification

The existing audited training runs used PyTorch with NVIDIA CUDA. PyTorch is open-source, while the CUDA toolkit and runtime introduce proprietary dependencies. Record that distinction in reproducibility claims. Provide and test a CPU-based execution path with verified open-source dependencies for training/inference reproduction, with platform-related numerical differences and expected compute cost documented. CPU execution alone does not establish this property. Review bundled numerical backends such as BLAS, and use an appropriately built open-source backend such as OpenBLAS where needed. Do not silently represent a CUDA-dependent execution path as fully open-source.

This record does not authorize new external-dataset training, a new GPU software stack or retraining existing results. Future compute choices must follow the user's open-source requirement and existing task authorization.

## Early feasibility and implementation gates

Estimate parameter, activation-buffer and feature-calculation costs while model development continues. Check usable memory macro dimensions, ports, timing and licenses early. Prototype the arithmetic and memory interfaces, then synthesize and create a trial floorplan before committing to the full hardware architecture. Include pads, memory, power distribution, routing space and protection in the full-chip budget.

The official Open Silicon Award currently specifies 5 mm² including the IHP padframe. Confirm the current applicable award and fabrication rules before finalising the floorplan. Parameter count or standard-cell synthesis area alone cannot establish full-chip fit.

Quantization, compact backbones, structured channel removal, arithmetic reuse and buffer scheduling are candidate reductions. Verify detection quality, numerical equivalence and latency after each selected modification.

## Physical verification and publication

Use the appropriate process-specific DRC/LVS decks and retain their versions and reports. The current ORFS SG13G2 configuration references a minimal DRC deck. A clean minimal check does not establish completion of the full applicable physical verification.

Publish the source, configuration, numerical model, weight provenance, RTL, testbenches, constraints, layout and supported reproduction steps. Build a clean-environment reproduction before claiming it works. Proposed Make targets are verify_model, verify_rtl, synth, layout, physical_checks and reproduce. Their implementation is pending.

The challenge rules currently allow Apache-2.0, CERN-OHL-P or CERN-OHL-S for sources and require CC-BY-4.0 for documentation. Check third-party redistribution terms before selecting project licenses or publishing artifacts. This workflow document does not itself apply a license to existing files.

## References

- SMACD rules https://smacd-conference.org/authors/open-source-design-challenge
- IHP Open PDK https://github.com/IHP-GmbH/IHP-Open-PDK
- OpenROAD-flow-scripts https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts
- SG13G2 platform https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/master/flow/platforms/ihp-sg13g2
- Verilator https://github.com/verilator/verilator
- cocotb https://github.com/cocotb/cocotb
