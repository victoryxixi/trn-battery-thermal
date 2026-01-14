# TRN Battery Thermal Model (Python)

This repository provides a Python implementation of a reduced-order **Thermal Resistance Network (TRN)** model for battery/module thermal simulation, including:
- TRN topology definition (nodes and thermal connections)
- Heat transfer modelling (conduction, busbar heat paths, and convection)
- ODE-based transient integration
- Export of temperatures, reaction states, and heat-flow bookkeeping to Excel

> **Note:** Plotting and figure-generation scripts are intentionally excluded from this open-source release.

---

## Reference & Origin

The modelling framework and governing equations implemented in this code are derived from the following peer-reviewed publication:

**Wu, Y., Yuen, A. C. Y., Mo, C., & Huang, X. (2025).**  
*Modelling and optimization of a thermal management and barrier integration structure by coupling CFD and reduced-order thermal resistance network.*  
**Energy Conversion and Management**, 343, 120188.

---

## Citation

If you use this code, or any part of it, in academic publications, reports, or derivative works, **please cite the following paper**:

Wu, Y., Yuen, A. C. Y., Mo, C., & Huang, X. (2025). Modelling and optimization of a thermal management and barrier integration structure by coupling CFD and reduced-order thermal resistance network. Energy Conversion and Management, 343, 120188.
