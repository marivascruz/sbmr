# X (Twitter) Launch Thread — `sbmr`: 3D Spatial Bayesian Meta-Regression on AlphaFold Pockets

> **Ready-to-Post Media Bundle:** Every video, high-res figure, banner, and square logo referenced below is staged together in [x_media/](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/).
>
> **Repositories & Portal:**
> - **Python Package (`sbmr`):** https://github.com/marivascruz/sbmr
> - **Interactive 44-Protein 3D Portal & Manuscript:** https://marivascruz.github.io/spatial-metaregression/

---

### Post 1 / 10 — Hook + 3Blue1Brown 1080p Animated Explainer Video 🎬

> **Attach Video:** [spatial_metaregression_3b1b_explainer.mp4](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/spatial_metaregression_3b1b_explainer.mp4) *(18.8 MB, 6:36, 1080p @ 24 fps H.264 + voiceover)*

Standard exome burden tests flatten a 3D protein into a 1D bag of residues.

Five pathogenic missense variants sitting 200 amino acids apart get swamped by 500 benign polymorphisms—and opposing gain/loss-of-function domains cancel out completely.

Today we’re open-sourcing **`sbmr`** — **3D Spatial Bayesian Meta-Regression** on 21,686 AlphaFold structures across **>1.1M exomes** in Bipolar Disorder, Epilepsy, IBD, and Standing Height.

Watch our 3Blue1Brown-style animated walkthrough (with live rotating 3D AlphaFold pockets!) 🧵👇

---

### Post 2 / 10 — Step 1: Proteome-Wide AlphaFold v6 Pocket Atlas & UniProt Benchmark

> **Attach Image:** [fig1_atlas_and_validation.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig1_atlas_and_validation.png)

![Figure 1 — AlphaFold v6 Pocket Atlas & UniProt Benchmark](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig1_atlas_and_validation.png)

**What we built first (Fig. 1):**

We scanned **21,686 human AlphaFold v6 structures** (19,282 genes) with a fast Numba 13-axis LIGSITE-style concavity detector (`8–30 ms/protein`):

• **(a–b)** Cataloged **163,171 geometric cavities**, including **92,636 prime druggable pockets** ($D_k \ge 0.70$) scored by volume, 13-axis enclosure depth, hydrophobicity, and pLDDT.
• **(c)** Benchmarked *unsupervised* against 200 reviewed UniProt enzymes/receptors (2,375 curated active & binding sites): **96.6% recall within 6 Å**, **88.6% within top-3 pockets**, **85.2% exact lining recall**, AUROC **0.768**.

It recovers the exact #1 pocket on `HDAC3` (valproate), `TYK2` (deucravacitinib), `NOD2` (ADP/ATP), `PTPN11` (SHP099), `ATP2A2`, and `PDE5A` (sildenafil).

---

### Post 3 / 10 — Step 2: Dual-Channel 3D Spatial Meta-Regression & 0.0000 Permutation FPR

> **Attach Image:** [fig2_calibration_and_perm_null.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig2_calibration_and_perm_null.png)

![Figure 2 — Exome Calibration, 3D Permutation Null & LOVO](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig2_calibration_and_perm_null.png)

Building on Nason *et al.*’s pioneering **3D Neighborhood Test (`3DNT`, medRxiv 2026)**, we embedded this pocket atlas into two calibrated spatial Bayesian engines:
• **`sBBMR`** (pseudocount-free Beta-Binomial Laplace for case–control exomes)
• **`sBGMR`** (exact closed-form conjugate Gaussian for quantitative traits)

Key trick: interacting 3D pocket proximity with continuous AlphaMissense ($\psi_{i,k}^{\text{3D}} \cdot x_{\text{AM},i}$) turns **benign variants inside the exact same pocket into local coverage controls**—and exact conditional Bayes factors isolate 3D gain above full non-spatial $M_7$.

**Look at Fig. 2:**
• **(a)** Flat calibration across 3 orders of magnitude in gene size — **0 giant-gene FPs** (`TTN < 0` in all 4 cohorts!).
• **(b)** Full-exome 3D coordinate-permutation null across **51,711 case–control pairs**: conditional FPR = **0.0000** (`0/17,869` Bipolar; `0/16,933` Epilepsy; `0/16,909` IBD).
• **(c)** Leave-One-Variant-Out (**LOVO**) cleanly separates true multi-allele 3D pockets from single-variant outliers.

---

### Post 4 / 10 — Bipolar Disorder (`BipEx v2`: 64,435 Cases / 168,101 Controls)

> **Attach Image:** [fig3_bipolar_spatial_discoveries.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig3_bipolar_spatial_discoveries.png)

![Figure 3 — Bipolar Disorder 3D Pocket Discoveries](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig3_bipolar_spatial_discoveries.png)

**Discovery #1 — Bipolar Disorder (BipEx v2, Fig. 3):**

Look at **Panel (b)**: rank all 18,000 genes by Druggable Pocket × AlphaMissense (`AF ≤ 10⁻⁴`) and **ALL TOP 6 EXOME-WIDE** are canonical synaptic, AIS, $\mathrm{Ca}^{2+}$-clearance, or metalloprotease genes: `ATP2B2`, `SPTBN4`, `SHANK1`, `SLC8A2`, `ATP2A2`, and `ADAM10`!

Now zoom into the 3D pocket domains **(c–e)**:
• **`SPTBN4` (RESCUED, Panel c):** Non-spatial `-0.83` → Pocket×AM **`+2.97`**. Obligate axon-initial-segment partner of GWAS hit `ANK3`! `M440I (6:0)` & `R527Q (2:1)` pack into one `1,400 Å³` white-space cavity.
• **`SHANK1` (Panel d):** Five case-only alleles spanning **191 residues in 1D** (`P80L 2:0`, `P122L 2:0`, `G271D 1:0`) fold directly onto one `1,016 Å³` prime pocket (`D = 0.83`, **`LOVO +2.77`**).
• **`ADAM10` (RESCUED, Panel e):** Missed by BipEx (`p = 0.062`), rescued right on its catalytic **★ $\mathrm{Zn}^{2+}$ active site (173/383/387)** — targeted by clinical inhibitor aderbasib!
• Plus rescued FDA-approved nitisinone target **`HPD`** (`LOVO +2.45`) and protective microglial protease **`CTSS`** (`GP +3.63`, 2,386 ChEMBL ligands).

---

### Post 5 / 10 — Epilepsy (`Epi25`): 7 Rescued Mendelian Genes + Novel K48 DUB `MINDY2`

> **Attach Image:** [fig4_epilepsy_and_ibd_spatial.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig4_epilepsy_and_ibd_spatial.png)

![Figure 4 — Epilepsy & IBD 3D Pocket Rescues](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig4_epilepsy_and_ibd_spatial.png)

**Discovery #2 — Epilepsy (`Epi25`, Fig. 4a, c, d):**

3D pocket modeling **rescues 7 ClinGen-definitive Mendelian epilepsy genes** missed by *both* the Epi25 browser and non-spatial models: `GRIN1`, `IRF2BPL`, `KCNT1`, `SCN8A`, `SCN2A`, `SETD1B`, and `RHOBTB2`!

• Look at **Panel (c) — `GRIN1` (DEE, rescued):** Ultra-rare pathogenic alleles (`S549R`, `Y647S`, `C798Y`) spanning 266 aa converge inside its `1,496 Å³` glycine co-agonist cavity (`★ Gly688/516`, `LOVO +2.95`, acamprosate target).
• Look at **Panel (d) — `MINDY2` (NOVEL white-space binder!):** A K48-specific deubiquitinase with **0 potent ChEMBL ligands** (`472 Å³`, $D = 0.88$, `Pocket×AM +3.13`, `LOVO +2.30`, replicated in focal `NAFE` `LOVO +2.02`). Rare epilepsy alleles (`R445Q 2:0`, `C266F 1:0`, `A270P 1:0`) hit directly onto its gold catalytic **★ `Cys266` nucleophile & `His448` proton acceptor**!

---

### Post 6 / 10 — Inflammatory Bowel Disease: Paneth-Cell ERAD, Autophagy & Heme Pockets

> **Reference:** Fig. 4b, e, f above *(or optionally re-attach a crop of Fig. 4 right half)*

**Discovery #3 — Inflammatory Bowel Disease (`IBD / CD / UC`, Fig. 4b, e, f):**

At **0/16,909** permutation conditional FPs, 3D spatial regression rescues core epithelial-barrier pathways missed by non-spatial models:

• **`SEL1L` (CD, Panel e):** Non-spatial `+0.01` → **`pSev +3.27`, `LOVO +2.40`** (replicated at `AF ≤ 10⁻⁴`: `+3.02`). The core HRD1–SEL1L ERAD adaptor essential for Paneth-cell secretory homeostasis!
• **`WDR81` (UC):** Non-spatial `-0.76` → **`cond +2.49`, `LOVO +1.82`** ($D = 0.80$, 121-aa convergence in an autophagy/endolysosomal BEACH regulator).
• **`AGMAT` (CD):** Rescued mucosal agmatinase (`GP +2.82`, $D = 0.77$).
• **Protective 3D clusters:** **`CYP3A5`** (axial heme `Cys441`, `LOVO +2.07`, 325-aa span) and **`SF3B1`** (`H3B-8800` spliceosome pocket, `GP +3.14`).
• Look at **Panel (f) — `NOD2`:** Crohn’s alleles (`L248R`, `G299D`) wrap directly around the gold **★ Walker-A `ADP 239/252`** stars inside its `2,008 Å³` NACHT cavity, while **`PLCG1`** maps straight onto its unliganded catalytic `His335/380` pocket ($D = 0.88$).

---

### Post 7 / 10 — Standing Height (`sBGMR`, 826k WES): Sildenafil-Targeted `PDE5A` & Opposing-Polarity `FGFR3`

> **Attach Image:** [fig5_standing_height_sbgmr.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig5_standing_height_sbgmr.png)

![Figure 5 — Standing Height Exact Closed-Form sBGMR & Opposing Polarity](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig5_standing_height_sbgmr.png)

**Discovery #4 — Standing Height (`826,066` exomes, 11.92M variants scanned in 53.9 s via exact closed-form `sBGMR`, Fig. 5):**

`sBGMR` rescues **72 genes** (`42` with `LOVO ≥ 1.5`) and resolves **45 opposing-polarity 3D pocket genes** where opposite effects live in different pockets of the same protein!

• **Panel (c) — `PDE5A` (RESCUED sildenafil target!):** Non-spatial `+1.34` → conditional **`+9.39`**, unified **`+10.52`**! Look at those emerald-green spheres (`H617R +1.83 SD`, `A783P +1.16 SD`, `D803A +0.23 SD`) clustering right on **★ `His613 / Zn²⁺ 617`** inside the `1,072 Å³` ($D = 0.91$) cGMP cavity: LoF variants *increase* stature, directly mirroring CNP–NPR2–cGMP growth-plate pharmacology!
• **Panel (d) — `FGFR3` (Opposing-Polarity Masterpiece):** Non-spatial `+17.2` → **`+72.7` (+56.1 conditional 3D gain!)**. Crimson activating dwarfism alleles (`G380R −3.73 SD`) separate cleanly in 3D from emerald LoF tall-stature alleles (`P460L +0.30 SD`) near **★ Kinase ATP 478–508**!
• **Panel (e) — `PCSK5` (RESCUED):** Non-spatial `-0.18` → **`LOVO +9.98`** (`2,056 Å³` subtilisin triad), alongside rescued **`PTCH1`** (`6,360 Å³`), **`BMP6`**, **`EZH1`** (tazemetostat), and Sotos overgrowth **`NSD1`** (missed by published burden scans!).

---

### Post 8 / 10 — Exciting Opportunity: Small-Molecule Binder Discovery Roadmap

> **Attach Image:** [fig6_binder_opportunity_atlas.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig6_binder_opportunity_atlas.png)

![Figure 6 — Cross-Trait Small-Molecule Binder & White-Space Pocket Atlas](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/fig6_binder_opportunity_atlas.png)

**Where the biggest drug-discovery opportunities lie (Fig. 6):**

Cross-referencing all **210 unique spotlight genes** against UniProt, DrugBank & ChEMBL partitions human-genetics-validated 3D pockets into three actionable tiers **(a–b)**:

1. **12 Approved Drug Repurposing Pockets:** `PDE5A` (sildenafil), `HPD` (nitisinone), `GRIN1` (acamprosate), `SLC6A1` (tiagabine), `NOD2` (mifamurtide), `NPR2` (vosoritide).
2. **43 Clinical & Potent Probe Pockets:** `ADAM10` (aderbasib), `CTSS` (2,386 ligands), `PTPN11` (SHP099), `SF3B1` (H3B-8800), `EZH1` (tazemetostat).
3. **92 Unliganded White-Space Prime Druggable Pockets ($D \ge 0.70$, $\mathrm{pLDDT} \ge 75$, `<5` ChEMBL ligands):** `SPTBN4` (`1,400 Å³`), `SHANK1` (`1,016 Å³`), `MINDY2` (`Cys266/His448`), `STXBP1` (`1,712 Å³`), `WDR81`, `PLCG1` (`His335/380`), `PTCH1` (`6,360 Å³`)!

Look at **Panel (c)**: unsupervised 3D rare-variant meta-regression lands residue-for-residue on curated catalytic and cofactor sites across every trait—giving chemists both the **exact pocket** and the **pharmacological direction**.

---

### Post 9 / 10 — What’s Next: AlphaFold-Multimer Interfaces & Structure-Guided Screening

What excites us most about the road ahead:
• **Complex interfaces:** Extending 13-axis pocket detection to AlphaFold-Multimer & AlphaFold 3 complexes to map *intermolecular* cavities (GABAA subunit junctions, HRD1–SEL1L ERAD pore).
• **Human-genetics-guided docking & DELs:** Feeding posterior pocket inclusion probabilities directly into ultra-large virtual screening, DNA-encoded libraries, and covalent binder design (starting with white-space hits like `MINDY2` Cys266 and `SHANK1`!).
• **Biobank-scale quantitative traits:** Because `sBGMR` is exact closed-form (54 seconds per trait for 12M coding variants!), we can map opposing-polarity 3D pockets across thousands of blood biomarkers, imaging phenotypes, and proteomics traits.

---

### Post 10 / 10 — Open-Source `sbmr` Package, Interactive 3D Portal & Manuscript 🚀

> **Attach Images:** [sbmr_logo.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/sbmr_logo.png) *(square emblem icon)* + [sbmr_banner.png](file:///Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/sbmr_banner.png) *(widescreen banner)*

![sbmr 3D Protein Pocket Emblem](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/sbmr_logo.png)
![sbmr Banner](/Users/bonanza/.gemini/antigravity/brain/96d6a7fb-27b2-450c-8b3e-96207c00d395/x_media/sbmr_banner.png)

Everything is open-source, tested, and ready to explore:

💻 **Python package & CLI (`sbmr` — `sBBMR`, `sBGMR` & 13-axis pocket detector):**
`pip install git+https://github.com/marivascruz/sbmr.git`
👉 https://github.com/marivascruz/sbmr

🌐 **Interactive 44-Protein 3D AlphaFold Pocket Explorer (orbit every rescued pocket in your browser!) + 3Blue1Brown Video:**
👉 https://marivascruz.github.io/spatial-metaregression/

📄 **Full 12-Page Manuscript (PDF):**
👉 https://marivascruz.github.io/spatial-metaregression/docs/spatial_metaregression_manuscript.pdf

Built in the Rivas Lab @ Stanford DBDS (`@StanfordDBDS`). Feedback, PRs, and pocket-docking collaborations welcome! 🧬🔬
