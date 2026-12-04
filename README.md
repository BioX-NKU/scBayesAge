# scBayesAge: a region-aware hierarchical Bayesian framework for profiling epigenetic age from single-cell methylomes

## Introduction

Single-cell DNA methylation (scDNAm) clocks offer opportunities to investigate the dynamics of biological aging among individual cells. However, sparse and uneven CpG coverage, together with complex cellular heterogeneity limits the development of single-cell epigenetic clocks. Here, we introduce scBayesAge, a region-aware hierarchical Bayesian framework for estimating epigenetic age from scDNAm data. By jointly modeling multiple CpGs through shared regional latent representations, scBayesAge integrates age-related information across observed sites without imputing missing CpGs, thereby effectively utilizing incomplete methylation profiles. Furthermore, it accommodates cellular heterogeneity by allowing cell-specific deviations from population-derived regional trajectories. 

## Workflow

<div align="center">
  <img src="framework.png" width="80%">
</div>

## Project structure

The project is organized into three main directories: `data`, `method`, and `example`.

```text
.
├── data/                  # Input methylation data and reference files
├── method/                # Source code and environments for scBayesAge
└── example/               # Prediction results and performance metrics
```

## Installation

The environment for scBayesAge can be created using:

```bash
cd method
conda env create -f scBayesAge_env.yaml
conda activate scBayesAge_env
```

## Usage

Example workflows and usage instructions are provided in the Jupyter notebooks under the `example/` directory.

The notebooks demonstrate:

- Construction of regional reference models.
- Single-cell epigenetic age prediction using Gibbs sampling.
- Posterior uncertainty quantification.