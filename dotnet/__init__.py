"""DoTNet — Document-and-Tabular Network for PAP-persistence prediction.

Four stages, one config file:

    extract    PSG reports (.docx/.pdf) -> page images, parsed variables, ColQwen2 embeddings
    train      image-only document pooler, then the mm_fcn multimodal model
    infer      predictions -> metrics, statistical tests, tables, figures
    explain    Shapley values, interaction indices, document saliency maps
"""

__version__ = "1.0.0"
