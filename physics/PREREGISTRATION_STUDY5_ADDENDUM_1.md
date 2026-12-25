# Study 5, addendum 1: implementation readings (2026-10-20 00:40, before any study-4 or study-5 result)

**What had been seen when this was written:**
- unit-test numbers;
- smoke timings.

No study-4 or study-5 classification output had been read.

## Accepted as implemented
1. **Ground terms need a bistatic kernel** (`tools/physics_study5_metal.py`).
   - The single-bounce path array → ground → target → array has phase k(|ET| + |ET′|), which a mirrored facet in the monostatic kernel cannot reproduce. So the direct term uses study 4's precise kernel unchanged, and a new kernel adds the 2Γ single-bounce and Γ² double-bounce terms.
   - Gate: these terms match a float64 reference within about 1e-5. The two-ray test against an independent analytic Fresnel/two-ray formula gives max 0.34 dB over 118 points (limit 0.5 dB); 2 deep-null points more than 25 dB below the direct return are excluded.
   - This is an addition for F1 only, not a replacement backend. F2, F3 and F4 use the study-4 kernel alone.
2. **Ground geometry:**
   - plane 1.2 m below the array centre; Γ per facet-element pair at its own grazing angle, TE/TM averaged, εr U(4, 6) per draw;
   - the study-4 body is kept, so knees are about 0.6 m above ground; lower legs and feet are not modelled (limit).
3. **Gait:**
   - legs ±20° in antiphase; arms ±15° opposite their same-side leg; bob ±2 cm at twice the gait rate;
   - side_leg objects move with the arm; under-coat objects get the bob plus ±5° sway;
   - phase drawn per look; matched-empty scenes keep the same pose, ground and motion error.
4. **Motion error:**
   - the "2 mm range error" is applied as a linear phase ramp across the aperture, which shifts the image laterally by up to about 10 cm at 25 m (1 m aperture), plus 10° white phase noise per element.
   - This reading models residual pointing/position error rather than defocus. It is harsh on the masked-footprint control, because the mask does not move. **Report masked AUROC for F2 with that caveat.**
5. **Second person:** always 0.5–2 m behind, so the main person shadows the second, not the other way round. A per-draw presence draw (p = 0.5) is shared across looks; the second person also walks under F-all.
6. **Classes per run:** F1–F3 use study 4's 8 classes; F4 and F-all use all 12. This overrides the prereg's cost phrase "two extra benign classes per factor run", which conflicted with one-factor-at-a-time.
7. **F4 reuse:** F4 reuses study 4's cached images for the 8 old classes, read-only, when all blocks exist and carry the exact-kernel stamp.
8. **Configuration rule:**
   - "farthest detectable stage" is the stage whose closest look is farthest, compared across single and cumulative stages;
   - ties go to the single look; cumulative {25} = single 25;
   - otherwise cumulative 25+15+8.
9. **Budget and order:**
   - **≤ 16 h:** F1, F2, F3, F4, F-all.
   - **Over 16 h:** F-all first, then F2, F1, F3, F4, taken greedily within 16 h; the rest are reported as not run.
   - **Projection from smoke:** 7–39 h depending on the stage chosen, dominated by the 2 m aperture at 8 m.
10. **Seed streams:** factor draws use separate seed streams, so study-4 baseline draws are bit-identical. Every factor is always drawn, so a draw shares εr, gait and second person across runs.

## Not changed
Decision rules, metrics, learners (3-seed L2), gates and limits stay as in `PREREGISTRATION_STUDY5.md`.
