# CLoD-FMRI: Multi-Axis Curriculum Learning for Low-Data fMRI Diffusion

## Paper Flow Diagram

```mermaid
graph TD
    A["<b>Input Data</b><br/>Real fMRI ROI×Time Matrices<br/>4 Classes: Healthy, Schz, ADHD, BD<br/>Total N=237 subjects"] -->|"Stratified Split<br/>70/15/15"| B["Train: 166<br/>Val: 35<br/>Test: 36"]
    
    B -->|"Standardize per-ROI"| C["Preprocessed Data<br/>Mean/Std from train set"]
    
    C -->|"Real data only"| D["<b>BASE Training Path</b>"]
    
    D --> E["Initialize U-Net Denoiser<br/>Class-conditional DDPM"]
    
    E --> F["<b>Multi-Axis Curriculum</b>"]
    
    F --> F1["<b>C1: Timestep/Noise</b><br/>Stage 1: t ∈ [0.75T, T)<br/>Stage 2: t ∈ [0.50T, T)<br/>Stage 3: t ∈ [0, T)<br/>Stage 4: t ∈ [0, 0.50T)"]
    
    F --> F2["<b>C2: EMA Denoising Difficulty</b><br/>Adaptive per-timestep loss<br/>Easy→Medium→Hard bands<br/>Evolves with training"]
    
    F --> F3["<b>C3: Subject SNR Proxy</b><br/>Stage 1: top 25% clean subjects<br/>Stage 2: top 50%<br/>Stage 3: top 75%<br/>Stage 4: 100% (all subjects)"]
    
    F1 --> G["Train BASE Model<br/>60 epochs<br/>AdamW + EMA weights<br/>AMP enabled"]
    F2 --> G
    F3 --> G
    
    G -->|"Converge"| H["BASE Checkpoint Saved<br/>MSE: 0.0795"]
    
    H -->|"Sample Synthetic"| I["<b>Sampling Phase</b><br/>Per-class budget: 80 samples<br/>Class-conditional reverse diffusion<br/>Using EMA weights"]
    
    I --> J["Synthetic Data Generated<br/>Real+Synthetic Pool Created"]
    
    J -->|"Real + Synthetic"| K["<b>AUG Training Path</b><br/>Fine-tune from BASE weights"]
    
    K --> L["Train AUG Model<br/>40 epochs<br/>Same curriculum enabled<br/>Mixed real+synthetic batches"]
    
    L -->|"Converge"| M["AUG Checkpoint Saved<br/>MSE: 0.0601"]
    
    H --> N["<b>Evaluation</b>"]
    M --> N
    
    N --> N1["<b>Primary Metric</b><br/>Validation MSE ε-space<br/>Uniform timestep sampling"]
    
    N --> N2["<b>Auxiliary Diagnostics</b><br/>• Per-ROI variance ratios<br/>• Temporal autocorrelation<br/>• Power Spectral Density"]
    
    N1 --> O["24% MSE Improvement<br/>BASE: 0.0795 → AUG: 0.0601"]
    N2 --> O
    
    O --> P["<b>Results Analysis</b>"]
    
    P --> P1["Distributional Comparison<br/>Real vs BASE vs AUG<br/>Mean/Std per-ROI"]
    
    P --> P2["Temporal Structure<br/>BASE: attenuated high-freq<br/>AUG: partially restored<br/>Both: underestimate lag>20"]
    
    P --> P3["Per-Stage Contribution<br/>C1: stabilizes early training<br/>C2: prevents plateauing<br/>C3: gradient flow stages 1-2"]
    
    P1 --> Q["<b>Conclusions</b><br/>✓ Multi-axis curriculum effective<br/>✓ Curriculum-guided augmentation beneficial<br/>✓ Practical recipe for low-data neuroimaging"]
    P2 --> Q
    P3 --> Q
    
    Q --> R["Future Work<br/>• Downstream task evaluation<br/>• Temporal architectures<br/>• Physiological grounding<br/>• Multi-site evaluation"]
    
    style A fill:#e1f5ff
    style D fill:#fff9c4
    style F fill:#f3e5f5
    style H fill:#e8f5e9
    style I fill:#fff3e0
    style K fill:#fff9c4
    style M fill:#e8f5e9
    style N fill:#f3e5f5
    style O fill:#c8e6c9
    style Q fill:#a5d6a7
```

## Key Components

### **Data Pipeline**
- Input: 237 subjects across 4 diagnostic classes
- Stratified split: 166 train / 35 val / 36 test
- Per-ROI standardization using training set statistics

### **BASE Training (Yellow)**
- U-Net denoiser with class conditioning
- **Three curriculum axes run in parallel:**
  - **C1:** Progressive timestep expansion (predetermined stages)
  - **C2:** Adaptive EMA loss-per-timestep (evolves with learning)
  - **C3:** Subject curriculum from easy→hard (SNR-based ranking)
- Result: 60 epochs → MSE 0.0795

### **Sampling (Orange)**
- Generate K=80 synthetic samples per class
- Class-conditional reverse diffusion
- Use EMA weights for stability

### **AUG Training (Yellow)**
- Initialize from BASE weights
- Train on real + synthetic mixture
- Same curriculum enabled
- Result: 40 epochs → MSE 0.0601 (24% improvement)

### **Evaluation (Purple)**
- **Primary:** MSE in ε-space with uniform timestep sampling
- **Auxiliary:** Variance ratios, autocorrelation, PSD
- **Analysis:** Per-stage curriculum contributions

### **Output (Green)**
- Improved validation performance
- Understanding of curriculum mechanisms
- Roadmap for downstream evaluation

