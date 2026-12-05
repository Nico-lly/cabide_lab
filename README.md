# Cabide Lab — guarda-roupa inteligente

Recebe fotos de usuários, remove o fundo, reconhece e separa as peças de roupa,
classifica em categorias e armazena.

**Etapa atual:** segmentação com o **U²-Net cloth segmentation** pré-treinado
([levindabhi/cloth-segmentation](https://github.com/levindabhi/cloth-segmentation)).
Uma imagem entra e sai um PNG transparente por peça.

| id | classe       | exemplos                  |
|----|--------------|---------------------------|
| 0  | `background` | fundo, pele, cabelo       |
| 1  | `upper_body` | camiseta, blusa, jaqueta  |
| 2  | `lower_body` | calça, saia, shorts       |
| 3  | `full_body`  | vestido, macacão          |

## Estrutura

```
cabide_lab/
├── configs/                 # YAMLs de configuração (modelo, pré/pós-processamento, saída)
│   └── segmentation.yaml
├── src/cabide_lab/          # código-fonte (pacote Python)
│   ├── config.py            # leitura de YAML e caminhos do projeto
│   ├── segmentation/
│   │   ├── u2net.py         # arquitetura U²-Net + carga do checkpoint
│   │   ├── segmenter.py     # ClothSegmenter: imagem -> mapa de classes
│   │   └── postprocess.py   # máscaras -> peças RGBA recortadas
│   ├── pipeline/
│   │   └── extract_garments.py  # GarmentExtractor: orquestra e salva
│   └── utils/io.py
├── scripts/                 # pontos de entrada de linha de comando
│   ├── download_weights.py
│   └── segment_image.py
├── notebooks/               # exploração e experimentos
├── models/checkpoints/      # pesos (.pth) — fora do git
├── data/
│   ├── raw/                 # fotos originais dos usuários
│   ├── interim/             # intermediários
│   ├── processed/           # peças segmentadas (saída)
│   └── samples/             # imagens de exemplo para testes/notebooks
├── outputs/                 # relatórios, figuras, logs
└── tests/
```

## Instalação

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# GPU NVIDIA (CUDA 12.8). Para CPU, omita o --index-url.
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
python scripts/download_weights.py
```

O script tenta o Google Drive original e, se falhar (o link costuma estourar a cota),
usa o mirror do Hugging Face `maiti/cloth-segmentation`, conferindo o SHA256.
O checkpoint é carregado com `torch.load(..., weights_only=True)`.

> **Windows:** se `import torch` falhar com *"Uma política de Controle de Aplicativo
> bloqueou este arquivo"* (`shm.dll`), o **Smart App Control** está bloqueando as DLLs do
> PyTorch. Isso é configurado em *Segurança do Windows → Controle de aplicativos e navegador*.

## Uso

Linha de comando (arquivo ou pasta):

```powershell
python scripts/segment_image.py data/raw/foto.jpg
python scripts/segment_image.py data/raw/ --out data/processed
```

Saída em `data/processed/<nome_da_foto>/`:

```
upper_body.png         # peça recortada com fundo transparente
upper_body_mask.png    # máscara binária
lower_body.png
_overlay.jpg           # visualização da segmentação sobre a foto
_segmentation.png      # mapa de classes colorido
metadata.json          # bbox, área, confiança por peça
```

Em Python:

```python
from cabide_lab.pipeline import GarmentExtractor

extractor = GarmentExtractor()
result = extractor.extract("data/raw/foto.jpg")
for piece in result.pieces:
    print(piece.label, piece.bbox, piece.confidence)
    piece.image.save(f"{piece.label}.png")
```

## Testes

```powershell
pytest
```

## Próximos passos

- Classificação fina (camiseta, camisa, calça jeans...) sobre as peças recortadas
- Re-treino / transfer learning do U²-Net com dataset próprio
- Separação de várias peças da mesma classe (ex.: camiseta + jaqueta)
- Armazenamento (banco de dados + catálogo do guarda-roupa)
