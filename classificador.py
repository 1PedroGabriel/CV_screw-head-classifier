"""Classificador de encaixe de parafuso (Fenda, Phillips, Allen, Background) via webcam.

Uso:
    python classificador.py              # webcam 0 (q, Esc ou o X da janela para sair)
                                         # Espaço (ou g) grava após 3 s; aperte de novo para parar
                                         # r seleciona com o mouse a área gravada
                                         # o controle deslizante ajusta o quadrado amarelo
    python classificador.py --camera 1   # outra webcam
    python classificador.py --testar     # acurácia sobre os *-samples.zip
"""
import argparse
import math
import time
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

PASTA = Path(__file__).parent
LIMIAR = 0.70  # abaixo disso a predição é mostrada como "Incerto"
FPS_GRAVACAO = 30
CONTAGEM = 3  # segundos entre apertar Espaço e começar a gravar
FONTE = cv2.FONT_HERSHEY_SIMPLEX
VERDE, CINZA, VERMELHO, PRETO = (40, 140, 40), (90, 90, 90), (0, 0, 200), (0, 0, 0)  # BGR


def carregar_modelo():
    modelo = Interpreter(model_path=str(PASTA / "model" / "model_unquant.tflite"))
    modelo.allocate_tensors()
    # labels.txt: "<indice> <nome>" por linha
    linhas = (PASTA / "model" / "labels.txt").read_text(encoding="utf-8").splitlines()
    classes = [linha.split(maxsplit=1)[1] for linha in linhas if linha.strip()]
    return modelo, classes


def quadrado_central(img, escala=1.0):
    """(x, y, lado) do quadrado central; escala 1.0 é o maior que cabe na imagem."""
    h, w = img.shape[:2]
    lado = max(1, int(min(h, w) * escala))
    return (w - lado) // 2, (h - lado) // 2, lado


def recortar_centro(img, escala=1.0):
    """Recorte quadrado central, como o Teachable Machine faz."""
    x, y, lado = quadrado_central(img, escala)
    return img[y:y + lado, x:x + lado]


def classificar(modelo, img_bgr, escala=1.0):
    """Retorna o vetor de probabilidades para uma imagem BGR."""
    img = cv2.resize(recortar_centro(img_bgr, escala), (224, 224), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    entrada = img.astype(np.float32)[None] / 127.5 - 1.0  # faixa [-1, 1]
    modelo.set_tensor(modelo.get_input_details()[0]["index"], entrada)
    modelo.invoke()
    return modelo.get_tensor(modelo.get_output_details()[0]["index"])[0]


def desenhar_tarja(img, texto, centro_x, base, fundo, escala=0.6):
    """Texto branco sobre tarja colorida, apoiada em `base` e centrada em `centro_x`.

    A tarja nunca sai pelos lados; se não couber acima de `base`, vai para baixo dela.
    """
    (largura, altura), descida = cv2.getTextSize(texto, FONTE, escala, 2)
    margem = 8
    total_l, total_a = largura + 2 * margem, altura + descida + 2 * margem
    x = max(0, min(centro_x - total_l // 2, img.shape[1] - total_l))
    y = base - total_a if base >= total_a else base + 4
    cv2.rectangle(img, (x, y), (x + total_l, y + total_a), fundo, -1)
    cv2.putText(img, texto, (x + margem, y + margem + altura), FONTE, escala,
                (255, 255, 255), 2 if escala >= 0.6 else 1, cv2.LINE_AA)


def abrir_gravacao(tamanho):
    """Cria um .mp4 (nome com data e hora) na raiz do projeto e retorna (video, caminho)."""
    caminho = PASTA / f"gravacao_{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
    video = cv2.VideoWriter(str(caminho), cv2.VideoWriter_fourcc(*"mp4v"), FPS_GRAVACAO, tamanho)
    if not video.isOpened():
        raise SystemExit(f"Não foi possível gravar em {caminho}.")
    print(f"Gravando em {caminho}")
    return video, caminho


def ajustar_area(area, largura, altura):
    """Limita (x, y, w, h) ao quadro, com lados pares (exigência do codec); None se vazia."""
    x, y, w, h = area
    x0, y0 = max(0, x), max(0, y)
    w = (min(largura, x + w) - x0) // 2 * 2
    h = (min(altura, y + h) - y0) // 2 * 2
    return (x0, y0, w, h) if w > 0 and h > 0 else None


def webcam(modelo, classes, indice):
    cam = cv2.VideoCapture(indice)
    if not cam.isOpened():
        raise SystemExit(f"Não foi possível abrir a webcam {indice}.")
    janela = "Classificador de parafusos"
    controle = "Quadrado %"
    cv2.namedWindow(janela)
    cv2.createTrackbar(controle, janela, 100, 100, lambda _: None)
    video = None
    area = None  # None grava o quadro inteiro
    comecar_em = None  # instante em que a contagem regressiva termina
    aviso, aviso_ate = "", 0.0
    try:
        while True:
            ok, quadro = cam.read()
            if not ok:
                print("Falha ao ler a webcam.")
                break
            quadro = cv2.flip(quadro, 1)  # espelha na horizontal
            # Mínimo de 10%: o controle vai até 0, e um recorte vazio não serve.
            escala = max(10, cv2.getTrackbarPos(controle, janela)) / 100
            probs = classificar(modelo, quadro, escala)
            melhor = int(np.argmax(probs))

            # Desenha depois de classificar, para o texto não entrar na rede.
            h, w = quadro.shape[:2]
            x, y, lado = quadrado_central(quadro, escala)
            cv2.rectangle(quadro, (x, y), (x + lado - 1, y + lado - 1), (0, 255, 255), 2)
            nome = classes[melhor] if probs[melhor] >= LIMIAR else "Incerto"
            fundo = CINZA if nome in ("Incerto", "Background") else VERDE
            desenhar_tarja(quadro, nome, x + lado // 2, y, fundo, 1.0)

            ax, ay, aw, ah = area or (0, 0, w, h)
            agora = time.monotonic()
            if comecar_em is not None and agora >= comecar_em:
                video, caminho = abrir_gravacao((aw, ah))
                inicio, gravados, comecar_em = agora, 0, None
            if video is not None:
                # Repete ou pula quadros para o vídeo durar o mesmo que o tempo real.
                devidos = int((time.monotonic() - inicio) * FPS_GRAVACAO) + 1
                while gravados < devidos:
                    video.write(quadro[ay:ay + ah, ax:ax + aw])
                    gravados += 1
            # Desenhados depois de gravar: aparecem só na janela.
            limpo = quadro.copy()
            if area is not None:
                cv2.rectangle(quadro, (ax, ay), (ax + aw - 1, ay + ah - 1), (0, 0, 255), 2)
            # Textos sem acento: a fonte do OpenCV não os desenha.
            if video is not None:
                minutos, segundos = divmod(int(agora - inicio), 60)
                desenhar_tarja(quadro, f"REC {minutos:02}:{segundos:02}", w, 0, VERMELHO)
                ajuda = "ESPACO: parar   Q: sair"
            elif comecar_em is not None:
                restante = math.ceil(comecar_em - agora)
                desenhar_tarja(quadro, str(restante), w // 2, h // 2, VERMELHO, 3.0)
                ajuda = "ESPACO: cancelar   Q: sair"
            else:
                ajuda = "ESPACO: gravar   R: area   Q: sair"
            desenhar_tarja(quadro, aviso if agora < aviso_ate else ajuda, 0, h, PRETO, 0.5)

            cv2.imshow(janela, quadro)
            tecla = cv2.waitKey(1) & 0xFF
            # A segunda condição é o X da janela; sem ela, o imshow a reabriria.
            if tecla in (ord("q"), 27) or cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
                break
            # O tamanho do vídeo é fixo, então a área não muda durante a contagem ou a gravação.
            if tecla == ord("r") and video is None and comecar_em is None:
                print("Arraste a área e aperte Enter. Para gravar o quadro inteiro, aperte c.")
                area = ajustar_area(cv2.selectROI(janela, limpo, False), w, h)
            if tecla in (ord(" "), ord("g")):
                if video is not None:
                    video.release()
                    video = None
                    aviso, aviso_ate = f"Salvo: {caminho.name}", time.monotonic() + 4
                    print(f"Gravação salva em {caminho}")
                elif comecar_em is not None:
                    comecar_em = None
                else:
                    comecar_em = time.monotonic() + CONTAGEM
    finally:
        if video is not None:
            video.release()
        cam.release()
        cv2.destroyAllWindows()


def testar(modelo, classes):
    """Matriz de confusão sobre as amostras. São dados de treino: não mede generalização."""
    matriz = np.zeros((len(classes), len(classes)), dtype=int)
    for real, classe in enumerate(classes):
        with zipfile.ZipFile(PASTA / f"{classe}-samples.zip") as arquivo:
            for nome in arquivo.namelist():
                dados = np.frombuffer(arquivo.read(nome), np.uint8)
                img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
                if img is not None:
                    matriz[real, np.argmax(classificar(modelo, img))] += 1

    print("Linhas = classe real, colunas = classe prevista")
    print(" " * 12 + "".join(f"{c:>12}" for c in classes))
    for classe, linha in zip(classes, matriz):
        acerto = linha[classes.index(classe)] / linha.sum()
        print(f"{classe:<12}" + "".join(f"{n:>12}" for n in linha) + f"   {acerto:.2%}")
    acuracia = matriz.trace() / matriz.sum()
    print(f"Acurácia total: {acuracia:.2%} ({matriz.sum()} imagens)")
    assert acuracia > 0.9, "Acurácia baixa: confira o pré-processamento e o labels.txt."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--testar", action="store_true")
    args = parser.parse_args()

    modelo, classes = carregar_modelo()
    if args.testar:
        testar(modelo, classes)
    else:
        webcam(modelo, classes, args.camera)
