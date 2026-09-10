# 🏗️ Project Structure & Organization Guide

**Last Updated:** 2026-04-09  
**Organization Phase:** 2 (Version-based categorization + Visualization cleanup + Model renaming)

---

## 📑 Table of Contents

1. [Overview](#overview)
2. [Folder Structure](#folder-structure)
3. [File Naming Conventions](#file-naming-conventions)
4. [Finding Files](#finding-files)
5. [Version History](#version-history)

---

## Overview

This project includes **3 research versions** organized by topic and fire scenarios:

- **v1_stress_prediction/** - Original stress prediction research (reserved)
- **v2_thermal_baseline/** - Baseline thermal deformation (Cases 1-2)
- **v3_fire_scenario/** - Fire exposure thermal deformation (Cases 3-4) ⭐ **CURRENT FOCUS**
- **ablation_studies/** - All ablation experiments (A-G)
- **archive/** - Historical results, old visualizations, deprecated methods
- **3d_visualizations/** - Case3/4 GIF animations (cleaned, only latest)

---

## Folder Structure

```
04_outputs/
│
├── 📦 v2_thermal_baseline/          (Baseline thermal deformation - Cases 1-2)
│   ├── ablation_G2_case1_improved_seed123/
│   │   └── checkpoints/
│   │       └── thermal_deformation_pinn_v2_case1_baseline.pt ✅
│   ├── ablation_G2_case1_improved_seed123_clean/
│   ├── ablation_G2_case1_improved_seed123_rerun1/
│   ├── ablation_G2_case1_improved_seed123_rerun2/
│   ├── ablation_G2_case2_improved_seed123/
│   │   └── checkpoints/
│   │       └── thermal_deformation_pinn_v2_case2_baseline.pt ✅
│   ├── thermal_case1_block_multiface/
│   └── thermal_case2_hollow_cylinder/
│
├── 🔥 v3_fire_scenario/             (Fire exposure - Cases 3-4) ⭐ ACTIVE
│   ├── ablation_G2_case3_uniform_fire_seed123/
│   │   └── checkpoints/
│   │       └── thermal_deformation_pinn_v3_case3_fire_uniform.pt ✅
│   ├── ablation_G2_case4_uniform_fire_cylinder_seed123/
│   │   └── checkpoints/
│   │       └── thermal_deformation_pinn_v3_case4_fire_cylinder.pt ✅
│   └── case3_case4_comparison/
│
├── 🧪 ablation_studies/             (All ablation experiments A-G)
│   ├── ablation_A_phys_stable/
│   ├── ablation_B_no_boundary_bc/
│   ├── ablation_C_no_physics_loss/
│   ├── ablation_D_single_branch/
│   ├── ablation_E_thermal_weight/
│   ├── ablation_F_early_stop_short/
│   └── ablation_G_no_shared_trunk/
│
├── 📹 3d_visualizations/            (Clean - Case3/4 only)
│   ├── case4_fire_cylinder_deformation.gif (Latest)
│   └── [Case3 GIF - if exists]
│
├── 🏢 v1_stress_prediction/         (Reserved for future)
│
└── 📦 archive/                      (Historical data, deprecated)
    ├── 2025-12-31_results/
    ├── 2026-01-20/
    ├── old_results/
    ├── thermal_training/
    ├── visualizations_old/
    ├── animations/
    ├── architecture_diagrams/
    ├── comparison_results/
    ├── error_analysis/
    ├── frame_data/
    ├── html_visualizations/
    ├── logs_data/
    ├── simulation_frames/
    ├── training_plots/
    ├── case2_G_summary.csv
    └── case2_summary.csv
```

---

## File Naming Conventions

### Model Files

Format: `thermal_deformation_pinn_v{VERSION}_{CASE}_{SCENARIO}.pt`

| File | Version | Case | Scenario | Location |
|------|---------|------|----------|----------|
| `thermal_deformation_pinn_v2_case1_baseline.pt` | v2 | Case1 | Block multi-face | v2_thermal_baseline/ |
| `thermal_deformation_pinn_v2_case2_baseline.pt` | v2 | Case2 | Hollow cylinder | v2_thermal_baseline/ |
| `thermal_deformation_pinn_v3_case3_fire_uniform.pt` | v3 | Case3 | Fire uniform block | v3_fire_scenario/ |
| `thermal_deformation_pinn_v3_case4_fire_cylinder.pt` | v3 | Case4 | Fire cylinder | v3_fire_scenario/ |

### GIF Files

| File | Purpose | Resolution |
|------|---------|-----------|
| `case3_fire_block_deformation.gif` | Case3 deformation animation | Strain-based coloring |
| `case4_fire_cylinder_deformation.gif` | Case4 deformation animation | Strain-based coloring |

### Training Logs

Located in each experiment folder:
- `training_metrics.csv` - Complete training history
- `validation_results.txt` - Final validation metrics
- `epoch_*.log` - Per-epoch details

---

## Finding Files

### 🔍 Quick Search

**Find Case3 model:**
```powershell
Get-ChildItem "v3_fire_scenario" -Recurse -Filter "*case3*fire_uniform*.pt"
```

**Find latest GIFs:**
```powershell
Get-ChildItem "3d_visualizations" -Filter "*.gif"
```

**Find all training logs:**
```powershell
Get-ChildItem "." -Recurse -Filter "training_metrics.csv"
```

### 📂 Manual Navigation

1. **For Case1-2 (Baseline):** Go to `v2_thermal_baseline/`
2. **For Case3-4 (Fire):** Go to `v3_fire_scenario/` ⭐
3. **For Ablation Studies:** Go to `ablation_studies/`
4. **For Deprecated Data:** Go to `archive/`

---

## Version History

### Phase 0 (Baseline)
- 4-case thermal PINN training completed
- Initial visualization with displacement-based coloring
- Identified performance imbalance issues

### Phase 1 (Current - 2026-04-09)
✅ **Completed:**
- GIF visualization fixed (strain-based, removes rigid body motion)
- Experimental results analyzed (Case1-4 performance comparison)
- Early stopping patience: 180 → 100
- Physics weight (Case3,4): 0.1 → 0.01
- Strong boundary conditions applied: u(x_ref) = 0

**Status:**
- Case1 Phase 1 training running (Process ID: 26532)
- Case2/3/4 Phase 1 training queued

**Result Locations:**
- v2_thermal_baseline/ (baseline models)
- v3_fire_scenario/ (fire scenario models)

### Phase 2 (Queued)
- 🎯 Planned improvements: disp_layers 3→5, temp_weight fine-tuning
- Expected start: After Phase 1 completion
- Documentation: See `improvement_strategy.py` in scripts/

### Cleanup Operations (2026-04-09)

| Operation | Items Affected | Result |
|-----------|-----------------|--------|
| Visualization cleanup | 18 PNGs + 8 old GIFs | Deleted, kept Case3/4 only |
| Folder consolidation | 10 analysis folders | Moved to archive/ |
| CSV cleanup | 2 summary files | Moved to archive/ |
| Model renaming | 12 model files | Renamed with v{}/case {}/scenario |

---

## 📊 Statistics

**Total Experiment Results:** 
- v2_thermal_baseline/: 7 folders (Case1-2 variations)
- v3_fire_scenario/: 4 folders (Case3-4 fire + comparison)
- ablation_studies/: 10 folders (Ablation A-G + variations)
- Total: **21 main experiments**

**Storage:**
- Cleaned visualizations: ~200MB freed
- Checkpoints stored: ~500MB
- Training logs: ~50MB

---

## ✨ Key Improvements Made

1. **Visualization:** Fixed rigid body motion issue, now pure strain visualization
2. **Organization:** Grouped by project version (v1/v2/v3) and topic
3. **Naming:** Clear model file names show version, case, and scenario
4. **Cleanup:** Removed redundant visualizations, old experiments archived
5. **Documentation:** This guide for easy navigation

---

## 🎯 Next Steps

1. **Monitor Phase 1 Training**
   - Check: `Get-Process python | Where {$_.WorkingSet -gt 1GB}`
   - Expected: ~3-4 hours total for Case1→4

2. **Analyze Phase 1 Results**
   - Run: `python scripts/analyze_experimental_results.py`
   - Compare: Phase 1 vs Phase 0 metrics

3. **Plan Phase 2**
   - If improvement > 10%: Continue with disp_layers adjustment
   - If improvement < 5%: Reconsider approach

4. **Archive Phase 1 Models**
   - Move to: v2_thermal_baseline / v3_fire_scenario
   - Tag: "Phase1_Improved"

---

## 📝 Notes

- **DO NOT delete archive/** unless old results are confirmed unnecessary
- **GIF files** in 3d_visualizations/ are cleaned to Case3/4 only
- **Model files** follow semantic versioning (v2=baseline, v3=fire)
- **Ablation studies** kept for ablation study validation
- **Training logs** contain detailed per-epoch metrics for debugging

---

**Questions?** Check corresponding experiment folder's `README.txt` or training logs.
