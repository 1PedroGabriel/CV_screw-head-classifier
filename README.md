# CV_screw-head-classifier

Classificador baseado em Rede Neural Convolucional (CNN) para reconhecimento em tempo real, via webcam, do tipo de encaixe na cabeça de parafusos (**Fenda**, **Phillips**, **Allen** e **Background**), treinado no **Google Teachable Machine** e executado em **Python** com **TensorFlow Lite**.

---

## Sobre o Projeto

Identificar o encaixe de um parafuso é um problema típico de **objetos pequenos (*tiny objects*)**, em que variações de iluminação, reflexos metálicos, foco e distância da câmera influenciam diretamente a acurácia.

O dataset foi coletado e treinado no **Google Teachable Machine** (modelo de imagem) com mais de 1.000 amostras por classe (total de **4.042 imagens**), e o modelo foi exportado em formato **TensorFlow Lite (`model_unquant.tflite`)** para inferência leve e rápida em Python.

### Classes e Dataset

| Índice | Classe | Arquivo de Amostras | Quantidade |
| :---: | :--- | :--- | :---: |
| `0` | **Phillips** | `Phillips-samples.zip` | 1.032 imagens |
| `1` | **Allen** | `Allen-samples.zip` | 1.002 imagens |
| `2` | **Fenda** | `Fenda-samples.zip` | 1.005 imagens |
| `3` | **Background** | `Background-samples.zip` | 1.003 imagens |

---

## Tecnologias e Ferramentas Utilizadas

- **Google Teachable Machine** — coleta das amostras e treinamento da CNN (arquitetura baseada em MobileNet, entrada `224×224`).
- **TensorFlow Lite (`model_unquant.tflite`)** — modelo exportado em ponto flutuante (não quantizado).
- **Python 3** — linguagem da aplicação de inferência.
- **[`ai-edge-litert`](https://pypi.org/project/ai-edge-litert/)** — runtime leve do Google para executar modelos `.tflite` sem precisar instalar o TensorFlow completo.
- **[`opencv-python`](https://pypi.org/project/opencv-python/)** — captura da webcam, pré-processamento, interface visual, controle deslizante e gravação de vídeos `.mp4`.
- **[`numpy`](https://pypi.org/project/numpy/)** — manipulação de arrays, normalização das imagens e cálculo da matriz de confusão.

---

## O que o Código Faz (`classificador.py`)

- **Classificação em tempo real via webcam:** captura o vídeo espelhado horizontalmente, recorta um quadrado central (mesmo padrão usado pelo Teachable Machine), redimensiona para `224×224`, converte `BGR → RGB`, normaliza para `[-1, 1]` e executa a inferência no modelo `.tflite`.
- **Ajuste dinâmico da área de foco (`Quadrado %`):** controle deslizante na janela que varia o tamanho do quadrado amarelo central (de 10% a 100%), útil para enquadrar parafusos pequenos em diferentes distâncias.
- **Limiar de confiança (`70%`):** exibe o rótulo previsto em tarja verde para `Phillips`, `Allen` e `Fenda`, ou em tarja cinza para `Background` e `Incerto` (quando a maior probabilidade fica abaixo de 70%).
- **Gravação de vídeo integrada:** grava vídeos `.mp4` a 30 FPS na raiz do projeto com contagem regressiva de 3 segundos e sincronização de quadros em tempo real, além de permitir selecionar uma região específica da tela para gravar.
- **Avaliação nas amostras (`--testar`):** executa o modelo sobre todas as imagens dos arquivos `*-samples.zip` e exibe a matriz de confusão, o acerto por classe e a acurácia total.

---

## Instruções de Instalação e Uso

### 1. Clonar o repositório
```bash
git clone https://github.com/1PedroGabriel/CV_screw-head-classifier.git
cd CV_screw-head-classifier
```

### 2. Criar ambiente virtual e instalar dependências

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Executar o classificador na webcam

```bash
# Webcam padrão (índice 0)
python classificador.py

# Selecionar outra câmera (ex.: webcam USB ou celular)
python classificador.py --camera 1
```

#### Controles durante a execução

| Controle / Tecla | Ação |
| :---: | :--- |
| Slider **`Quadrado %`** | Ajusta o tamanho do quadrado amarelo central usado na classificação (mínimo 10%) |
| **`Espaço`** ou **`g`** | Inicia contagem regressiva de 3s para gravar `.mp4` (aperte novamente para cancelar ou parar) |
| **`r`** | Seleciona com o mouse a área do quadro que será gravada (`Enter` confirma; `c` volta ao quadro inteiro) |
| **`q`**, **`Esc`** ou **`X`** | Encerra o programa |

Os vídeos gravados são salvos automaticamente na raiz do projeto com o formato `gravacao_AAAAMMDD_HHMMSS_ffffff.mp4`.

### 4. Executar o teste de matriz de confusão nas amostras

```bash
python classificador.py --testar
```

> **Nota:** o modo `--testar` avalia o modelo sobre os arquivos `*-samples.zip` (amostras de treinamento) para verificar o carregamento, o pré-processamento e o mapeamento de `labels.txt` — ele não substitui os testes práticos em diferentes condições de iluminação e distância na webcam.
