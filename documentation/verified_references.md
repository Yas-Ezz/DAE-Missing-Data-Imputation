# Verified bibliography candidates

IEEE-style entries are ordered alphabetically by first author. Numbers here are provisional. Keep only sources cited in the paper and renumber alphabetically after selection.

[1] N. Abiri, B. Linse, P. Edén, and M. Ohlsson, “Establishing strong imputation performance of a denoising autoencoder in a wide range of missing data problems,” *Neurocomputing*, vol. 365, pp. 137–146, 2019, doi: 10.1016/j.neucom.2019.07.065. Evidence for DAE performance varying with missing-data scenarios. [Author institution record](https://portal.research.lu.se/en/publications/establishing-strong-imputation-performance-of-a-denoising-autoenc/)

[2] M. C. Ahuchogu, M. Sharma, S. Sankhyadhar, M. Pandey, E. Howard, and N. Al Said, “Data imputation with deep learning: AI techniques for handling missing or noisy data,” *Eksplorium*, vol. 46, no. 1, pp. 574–585, 2025. The venue-hosted PDF verifies metadata. Prefer controlled primary studies for substantive comparison and omit this item unless necessary. [Venue PDF](https://eksplorium.com/index.php/journal/article/download/65/40/122)

[3] T. Du, L. Melis, and T. Wang, “ReMasker: Imputing tabular data with masked autoencoding,” in *Proc. Int. Conf. Learning Representations*, 2024. Source for random re-masking and transformer design. Exp07 is a reduced-budget independent adaptation. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/258d234a229d1612a565f9d9a63e3e80-Abstract-Conference.html)

[4] M. Dupuy, M. Chavent, and R. Dubois, “mDAE: Modified Denoising AutoEncoder for missing data imputation,” in *Proc. European Symp. Artificial Neural Networks, Computational Intelligence and Machine Learning*, 2026. Motivation for excluding unavailable targets from the loss. [ESANN proceedings paper](https://www.esann.org/sites/default/files/proceedings/2026/ES2026-68.pdf)

[5] L. Gondara and K. Wang, “MIDA: Multiple imputation using denoising autoencoders,” in *Proc. Pacific-Asia Conf. Knowledge Discovery and Data Mining*, 2018, pp. 260–272, doi: 10.1007/978-3-319-93040-4_21. Supports discussion of overcomplete DAEs and multiple imputation as related work. [Publisher](https://doi.org/10.1007/978-3-319-93040-4_21)

[6] A. Jolicoeur-Martineau, K. Fatras, and T. Kachman, “Generating and imputing tabular data via diffusion and flow-based gradient-boosted trees,” in *Proc. Int. Conf. Artificial Intelligence and Statistics*, PMLR, vol. 238, pp. 1288–1296, 2024. Optional tree/diffusion context. This model was outside the benchmark. [PMLR](https://proceedings.mlr.press/v238/jolicoeur-martineau24a.html)

[7] Y. Liu, T. Ajanthan, H. Husain, and V. Nguyen, “Self-supervision improves diffusion models for tabular data imputation,” in *Proc. ACM Int. Conf. Information and Knowledge Management*, 2024, doi: 10.1145/3627673.3679829. Optional related work. [ACM DOI](https://doi.org/10.1145/3627673.3679829) · [Authors’ preprint](https://arxiv.org/abs/2407.18013)

[8] V. Ochs, F. Bieder, S. el Hadramy, P. Friedrich, S. Taha-Mehlitz, A. Taha, and P. C. Cattin, “TabINR: An implicit neural representation framework for tabular data imputation,” arXiv:2510.01136, 2025. Verified as a preprint. It cannot establish a causal dimensionality result for this project's datasets. [arXiv](https://arxiv.org/abs/2510.01136)

[9] R. C. Pereira, M. S. Santos, P. P. Rodrigues, and P. H. Abreu, “Reviewing autoencoders for missing data imputation: Technical trends, applications and outcomes,” *J. Artif. Intell. Res.*, vol. 69, pp. 1255–1285, 2020, doi: 10.1613/jair.1.12312. Survey context. Prefer direct studies for performance claims. [JAIR](https://doi.org/10.1613/jair.1.12312)

[10] D. B. Rubin, “Inference and missing data,” *Biometrika*, vol. 63, no. 3, pp. 581–592, 1976, doi: 10.1093/biomet/63.3.581. Foundational reference for mechanisms and ignorability. [Publisher](https://doi.org/10.1093/biomet/63.3.581)

[11] D. J. Stekhoven and P. Bühlmann, “MissForest—non-parametric missing value imputation for mixed-type data,” *Bioinformatics*, vol. 28, no. 1, pp. 112–118, 2012, doi: 10.1093/bioinformatics/btr597. Cite the original for related work. The local **bounded iterative forest** uses a numeric random-forest regressor inside sklearn's iterative imputer. [Indexed record](https://pubmed.ncbi.nlm.nih.gov/22039212/) · [Author repository copy](https://www.research-collection.ethz.ch/bitstream/handle/20.500.11850/45362/btr597.pdf?sequence=2)

[12] Y. Sun, J. Li, Y. Xu, T. Zhang, and X. Wang, “Deep learning versus conventional methods for missing data imputation: A review and comparative study,” *Expert Syst. Appl.*, vol. 227, Art. no. 120201, 2023, doi: 10.1016/j.eswa.2023.120201. Benchmark context with different methods and missingness regimes. [Publisher](https://doi.org/10.1016/j.eswa.2023.120201)

[13] S. van Buuren and K. Groothuis-Oudshoorn, “mice: Multivariate imputation by chained equations in R,” *J. Stat. Softw.*, vol. 45, no. 3, pp. 1–67, 2011, doi: 10.18637/jss.v045.i03. The local **iterative Bayes** baseline uses BayesianRidge and produces one completed dataset with posterior sampling disabled. [Original MICE](https://www.jstatsoft.org/article/view/v045i03) · [sklearn implementation](https://scikit-learn.org/stable/modules/impute.html)

[14] A. Vergara, “Gas Sensor Array Drift Dataset,” UCI Machine Learning Repository, 2012, doi: 10.24432/C5RP6W. Dataset identity and feature/batch provenance. [UCI](https://doi.org/10.24432/C5RP6W)

[15] P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol, “Extracting and composing robust features with denoising autoencoders,” in *Proc. 25th Int. Conf. Machine Learning*, 2008, pp. 1096–1103, doi: 10.1145/1390156.1390294. Denoising objective provenance. [ACM](https://doi.org/10.1145/1390156.1390294)

[16] I.-C. Yeh, “Default of Credit Card Clients,” UCI Machine Learning Repository, 2016. Dataset identity, field definitions, and source acquisition. [UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

[17] J. Yoon, J. Jordon, and M. van der Schaar, “GAIN: Missing data imputation using generative adversarial nets,” in *Proc. 35th Int. Conf. Machine Learning*, PMLR, vol. 80, pp. 5689–5698, 2018. Related method outside the tested grid. [PMLR](https://proceedings.mlr.press/v80/yoon18a.html)

[18] H. Zhang, L. Fang, Q. Wu, and P. S. Yu, “DiffPuter: Empowering diffusion models for missing data imputation,” in *Proc. Int. Conf. Learning Representations*, 2025. Optional diffusion context outside the tested grid. [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/9e2ad37b8899366767df9319efc6f4de-Paper-Conference.pdf)

## Corrections and omissions

- **Unverified.** The archived proposal credits S. Chen, L. Zhao, and R. Kumar with “Modern Denoising Autoencoders for Tabular Data Imputation: A Benchmark Study,” ICML 2024. Searches of the exact title and PMLR venue did not establish a matching primary record. Omit the citation. The corresponding proposal text names Vincent et al., whose actual paper is [15]. [ICML 2024 proceedings](https://proceedings.mlr.press/v235/)
- **Misattributed.** The proposal attributes “Establishing strong imputation performance…” to Gondara and Wang. The verified authors are Abiri, Linse, Edén and Ohlsson [1]. Gondara and Wang authored MIDA [5].
- **Version update.** Replace the progress report's MIDA and Liu et al. preprint-only citations with the 2018 and 2024 proceedings versions where appropriate.
- **Scope.** ReMasker’s paper identifies the published method. Report the local experiment as the reduced-budget ReMasker-inspired inductive implementation and reference the reproducible local configuration. No claim about its comparison to the original 600-epoch regimen is justified. [Exp07 provenance](exp07_execution.md)
