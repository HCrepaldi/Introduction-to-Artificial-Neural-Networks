# =============================================================================
# Introducao as Redes Neurais Artificiais
# Projeto 5 - Redes Neurais Convolucionais (CNN)
# Autor: Henrique Crepaldi - RA 120410
#
# Tema: classificacao de imagens no CIFAR-10. Eu implemento e comparo varias
#       topologias de CNN, escolho as duas melhores (top-2) pela validacao,
#       calculo a matriz de confusao delas e, por fim, treino uma MLP para
#       comparar acuracia e numero de parametros contra a CNN.
#
# Nota sobre o dataset: a minha ideia inicial era usar um dataset PROPRIO, com
# imagens que eu mesmo extrairia de videos da competicao SAE Brasil AeroDesign
# (decolagem de aeromodelos). Como a preparacao exigiria extracao manual dos
# frames e uma limpeza cuidadosa (muitos trechos sem aeromodelo visivel), o
# tempo de preparo inviabilizou usar esse dataso neste projeto. Por isso eu
# escolhi o CIFAR-10, que inclusive tem a classe "aviao" - mantendo um fio de
# ligacao com a minha motivacao original.
# =============================================================================

# Eu configuro o cache do matplotlib antes de importar, por seguranca em
# ambientes com HOME somente-leitura (na minha maquina isso e inofensivo).
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

import time
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend sem tela: eu so salvo os PNGs
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms

from sklearn.metrics import confusion_matrix, accuracy_score

# -----------------------------------------------------------------------------
# Reprodutibilidade: eu fixo a SEED em todas as fontes de aleatoriedade, como
# faco em todos os projetos da disciplina.
# -----------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Eu uso a GPU (minha RTX 3050) se estiver disponivel; senao, caio para CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Pastas de saida.
FIG_DIR = "figuras_projeto5"
DATA_DIR = "dados_cifar10"   # o torchvision baixa o CIFAR-10 aqui
os.makedirs(FIG_DIR, exist_ok=True)

# Nomes das 10 classes do CIFAR-10 (em ingles, como o dataset fornece).
CLASSES = ["aviao", "automovel", "passaro", "gato", "veado",
           "cachorro", "sapo", "cavalo", "navio", "caminhao"]


# =============================================================================
# 1) DADOS: CIFAR-10 COM SPLIT TREINO / VALIDACAO / TESTE (SEM VAZAMENTO)
# =============================================================================
def preparar_dados(batch_size=128, frac_val=0.1):
    """Eu baixo o CIFAR-10 e monto os DataLoaders de treino, validacao e teste.

    Cuidado com vazamento de dados: eu calculo a media/desvio de normalizacao a
    partir de valores padrao do CIFAR-10 (estatisticas conhecidas do conjunto
    de treino), e separo uma fracao do treino para validacao ANTES de qualquer
    ajuste de hiperparametro. O conjunto de teste oficial eu so uso no final.
    """
    # Estatisticas padrao do CIFAR-10 (media e desvio por canal RGB).
    media = (0.4914, 0.4822, 0.4465)
    desvio = (0.2470, 0.2435, 0.2616)

    # No treino eu uso aumento de dados (data augmentation) leve: recorte com
    # padding e espelhamento horizontal. Isso ajuda a generalizar e reduz
    # overfitting - mas eu aplico SO no treino, nunca em validacao/teste.
    transform_treino = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(media, desvio),
    ])
    transform_teste = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(media, desvio),
    ])

    # Conjunto de treino completo (com augmentation) e o oficial de teste.
    treino_full = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=transform_treino)
    teste = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=transform_teste)

    # Eu separo uma fatia do treino para validacao. Para a validacao eu quero
    # as imagens SEM augmentation, entao eu crio uma segunda copia do dataset de
    # treino com o transform de teste e uso os mesmos indices sorteados.
    n_total = len(treino_full)
    n_val = int(n_total * frac_val)
    n_treino = n_total - n_val

    # Sorteio reprodutivel dos indices (gerador com a minha SEED).
    g = torch.Generator().manual_seed(SEED)
    treino_idx, val_idx = random_split(range(n_total), [n_treino, n_val],
                                       generator=g)

    treino_sem_aug = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=False, transform=transform_teste)

    treino_ds = torch.utils.data.Subset(treino_full, list(treino_idx))
    val_ds = torch.utils.data.Subset(treino_sem_aug, list(val_idx))

    # num_workers acelera o carregamento; pin_memory ajuda no uso da GPU.
    comum = dict(num_workers=4, pin_memory=(DEVICE.type == "cuda"), persistent_workers=True)
    dl_treino = DataLoader(treino_ds, batch_size=batch_size, shuffle=True, **comum)
    dl_val = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **comum)
    dl_teste = DataLoader(teste, batch_size=batch_size, shuffle=False, **comum)

    print(f"Dados: treino={len(treino_ds)} | val={len(val_ds)} "
          f"| teste={len(teste)}")
    return dl_treino, dl_val, dl_teste


# =============================================================================
# 2) ARQUITETURAS: 6 TOPOLOGIAS DE CNN + 1 MLP DE COMPARACAO
# =============================================================================
# Para atender o enunciado (avaliar >5 topologias), eu defino 6 CNNs que variam
# em profundidade, numero de filtros, uso de BatchNorm e de Dropout. A ideia e
# enxergar o efeito de cada escolha de projeto na acuracia e no numero de
# parametros. Eu construo as redes de forma parametrizavel para manter o codigo
# limpo e a comparacao justa.

def bloco_conv(c_in, c_out, batchnorm):
    """Eu monto um bloco convolucional reutilizavel: conv 3x3 -> (BN) -> ReLU.

    O padding=1 mantem a dimensao espacial; a reducao de tamanho fica a cargo
    do MaxPool, que eu aplico ao final de cada estagio.
    """
    camadas = [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)]
    if batchnorm:
        camadas.append(nn.BatchNorm2d(c_out))
    camadas.append(nn.ReLU(inplace=True))
    return camadas


class CNN(nn.Module):
    """CNN parametrizavel para o CIFAR-10 (imagens 3x32x32, 10 classes).

    `estagios` e uma lista com o numero de filtros de cada estagio. Cada estagio
    tem um ou dois blocos convolucionais seguidos de um MaxPool 2x2 (que divide
    a resolucao por 2). No final eu uso um classificador denso.
    """

    def __init__(self, estagios, blocos_por_estagio=1, batchnorm=False,
                 dropout=0.0, n_classes=10):
        super().__init__()
        camadas = []
        c_in = 3  # CIFAR-10 e colorido (RGB)
        for c_out in estagios:
            for b in range(blocos_por_estagio):
                camadas += bloco_conv(c_in if b == 0 else c_out, c_out, batchnorm)
            camadas.append(nn.MaxPool2d(2))  # reduz a resolucao pela metade
            c_in = c_out
        self.extrator = nn.Sequential(*camadas)

        # Depois de len(estagios) poolings, a imagem 32x32 vira 32/2^n.
        lado = 32 // (2 ** len(estagios))
        self.achatado = c_in * lado * lado

        classificador = []
        if dropout > 0:
            classificador.append(nn.Dropout(dropout))
        classificador.append(nn.Linear(self.achatado, n_classes))
        self.classificador = nn.Sequential(*classificador)

    def forward(self, x):
        x = self.extrator(x)
        x = torch.flatten(x, 1)  # achato mantendo a dimensao de batch
        return self.classificador(x)


class MLP(nn.Module):
    """MLP de comparacao: eu achato a imagem e uso camadas totalmente conectadas.

    O objetivo e mostrar, lado a lado com a CNN, que a MLP precisa de MUITO mais
    parametros (porque nao compartilha pesos como a convolucao) e ainda assim
    costuma ter acuracia menor em imagens.
    """

    def __init__(self, oculta=512, n_classes=10, dropout=0.2):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, oculta),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(oculta, oculta),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(oculta, n_classes),
        )

    def forward(self, x):
        return self.rede(x)


def definir_topologias():
    """Eu defino as 6 topologias de CNN que vou comparar.

    Eu nomeio cada uma de forma descritiva e vario os fatores de projeto:
      - profundidade (quantos estagios/filtros),
      - largura (numero de filtros),
      - BatchNorm (normalizacao que estabiliza e acelera o treino),
      - Dropout (regularizacao que combate overfitting).
    """
    return {
        # 1) Rede rasa e simples: 2 estagios, poucos filtros, sem BN nem dropout.
        "CNN1_rasa":        dict(estagios=[32, 64], blocos_por_estagio=1,
                                 batchnorm=False, dropout=0.0),
        # 2) Mesma profundidade, mas com BatchNorm.
        "CNN2_rasa_BN":     dict(estagios=[32, 64], blocos_por_estagio=1,
                                 batchnorm=True, dropout=0.0),
        # 3) Tres estagios (mais profunda), com BatchNorm.
        "CNN3_media_BN":    dict(estagios=[32, 64, 128], blocos_por_estagio=1,
                                 batchnorm=True, dropout=0.0),
        # 4) Tres estagios + BatchNorm + Dropout (regularizada).
        "CNN4_media_BN_DP": dict(estagios=[32, 64, 128], blocos_por_estagio=1,
                                 batchnorm=True, dropout=0.3),
        # 5) Mais larga: tres estagios com o dobro de filtros.
        "CNN5_larga_BN_DP": dict(estagios=[64, 128, 256], blocos_por_estagio=1,
                                 batchnorm=True, dropout=0.3),
        # 6) Mais profunda: dois blocos conv por estagio (estilo VGG), BN+DP.
        "CNN6_vgg_BN_DP":   dict(estagios=[64, 128, 256], blocos_por_estagio=2,
                                 batchnorm=True, dropout=0.4),
    }


def contar_parametros(modelo):
    """Eu conto o numero de parametros treinaveis do modelo."""
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


# =============================================================================
# 3) TREINO (COM EARLY STOPPING NA VALIDACAO) E AVALIACAO
# =============================================================================
def treinar(modelo, dl_treino, dl_val, lr=1e-3, max_epocas=30, paciencia=6,
            verbose=False):
    """Eu treino o modelo e uso a validacao para parar cedo (early stopping).

    A cada epoca eu meco a perda e a acuracia de validacao; quando a acuracia
    para de melhorar por `paciencia` epocas, eu interrompo e restauro os
    melhores pesos. Guardo o historico para plotar as curvas de aprendizagem.
    """
    modelo = modelo.to(DEVICE)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=lr)

    melhor_acc = 0.0
    melhor_estado = None
    sem_melhora = 0
    hist = {"treino_loss": [], "val_loss": [], "treino_acc": [], "val_acc": []}

    for epoca in range(max_epocas):
        # ---- treino ----
        modelo.train()
        perda_soma, acertos, total = 0.0, 0, 0
        for xb, yb in dl_treino:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            otimizador.zero_grad()
            logits = modelo(xb)
            perda = criterio(logits, yb)
            perda.backward()
            otimizador.step()
            perda_soma += perda.item() * len(xb)
            acertos += (logits.argmax(1) == yb).sum().item()
            total += len(xb)
        tr_loss, tr_acc = perda_soma / total, acertos / total

        # ---- validacao ----
        va_loss, va_acc = avaliar_loss_acc(modelo, dl_val, criterio)

        hist["treino_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        hist["treino_acc"].append(tr_acc)
        hist["val_acc"].append(va_acc)

        if verbose:
            print(f"    epoca {epoca+1:02d} | treino_acc={tr_acc:.3f} "
                  f"| val_acc={va_acc:.3f}")

        # ---- early stopping pela acuracia de validacao ----
        if va_acc > melhor_acc + 1e-4:
            melhor_acc = va_acc
            melhor_estado = {k: v.detach().clone()
                             for k, v in modelo.state_dict().items()}
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break

    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    hist["melhor_val_acc"] = melhor_acc
    return hist


def avaliar_loss_acc(modelo, dl, criterio):
    """Eu calculo perda e acuracia media em um DataLoader (sem gradiente)."""
    modelo.eval()
    perda_soma, acertos, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = modelo(xb)
            perda_soma += criterio(logits, yb).item() * len(xb)
            acertos += (logits.argmax(1) == yb).sum().item()
            total += len(xb)
    return perda_soma / total, acertos / total


def prever_tudo(modelo, dl):
    """Eu retorno (y_verdadeiro, y_previsto) para o DataLoader inteiro."""
    modelo.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE)
            pred = modelo(xb).argmax(1).cpu().numpy()
            y_pred.append(pred)
            y_true.append(yb.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


# =============================================================================
# 4) GRAFICOS PARA O RELATORIO
# =============================================================================
def plot_amostras(dl, caminho):
    """Eu ploto algumas imagens do CIFAR-10 com seus rotulos (ilustracao)."""
    media = np.array([0.4914, 0.4822, 0.4465])
    desvio = np.array([0.2470, 0.2435, 0.2616])
    xb, yb = next(iter(dl))
    fig, axes = plt.subplots(2, 6, figsize=(11, 4))
    for i, ax in enumerate(axes.flat):
        img = xb[i].numpy().transpose(1, 2, 0) * desvio + media  # desnormalizo
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(CLASSES[yb[i].item()], fontsize=9)
        ax.axis("off")
    plt.suptitle("Amostras do CIFAR-10")
    plt.tight_layout()
    plt.savefig(caminho, dpi=130)
    plt.close()


def plot_comparativo_topologias(resultados, caminho):
    """Eu ploto acuracia de validacao x numero de parametros de cada topologia."""
    nomes = list(resultados.keys())
    accs = [resultados[n]["val_acc"] * 100 for n in nomes]
    params = [resultados[n]["params"] / 1e6 for n in nomes]  # em milhoes

    fig, ax1 = plt.subplots(figsize=(11, 5))
    x = np.arange(len(nomes))
    barras = ax1.bar(x, accs, color="#2563eb", alpha=0.85)
    ax1.set_ylabel("acuracia de validacao (%)", color="#2563eb")
    ax1.set_ylim(0, 100)
    ax1.set_xticks(x)
    ax1.set_xticklabels(nomes, rotation=30, ha="right", fontsize=8)
    for b, a in zip(barras, accs):
        ax1.text(b.get_x() + b.get_width()/2, a + 1, f"{a:.1f}",
                 ha="center", fontsize=8)

    # Eixo secundario: numero de parametros (linha).
    ax2 = ax1.twinx()
    ax2.plot(x, params, "o-", color="#d97706", lw=2)
    ax2.set_ylabel("parametros (milhoes)", color="#d97706")

    plt.title("Topologias de CNN: acuracia (barras) x parametros (linha)")
    plt.tight_layout()
    plt.savefig(caminho, dpi=130)
    plt.close()


def plot_curvas(hists, caminho):
    """Eu ploto as curvas de aprendizagem (acuracia) dos 2 melhores modelos."""
    plt.figure(figsize=(11, 4.5))
    for nome, h in hists.items():
        plt.plot(h["treino_acc"], label=f"{nome} - treino", lw=1.6)
        plt.plot(h["val_acc"], "--", label=f"{nome} - validacao", lw=1.6)
    plt.xlabel("epoca")
    plt.ylabel("acuracia")
    plt.title("Curvas de aprendizagem dos 2 melhores modelos (top-2)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(caminho, dpi=130)
    plt.close()


def plot_matriz_confusao(y_true, y_pred, titulo, caminho):
    """Eu ploto a matriz de confusao normalizada por linha (fracao por classe)."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("classe prevista"); ax.set_ylabel("classe verdadeira")
    ax.set_title(titulo)
    # Eu escrevo o valor em cada celula para facilitar a leitura.
    for i in range(10):
        for j in range(10):
            v = cm_norm[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if v > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(caminho, dpi=130)
    plt.close()


def plot_cnn_vs_mlp(res_cnn, res_mlp, caminho):
    """Eu comparo a melhor CNN com a MLP: acuracia e numero de parametros."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    nomes = ["melhor CNN", "MLP"]
    accs = [res_cnn["acc"] * 100, res_mlp["acc"] * 100]
    params = [res_cnn["params"] / 1e6, res_mlp["params"] / 1e6]

    ax1.bar(nomes, accs, color=["#2563eb", "#9333ea"])
    ax1.set_ylabel("acuracia de teste (%)"); ax1.set_ylim(0, 100)
    for i, a in enumerate(accs):
        ax1.text(i, a + 1, f"{a:.1f}%", ha="center")
    ax1.set_title("Acuracia")

    ax2.bar(nomes, params, color=["#2563eb", "#9333ea"])
    ax2.set_ylabel("parametros (milhoes)")
    for i, p in enumerate(params):
        ax2.text(i, p, f"{p:.2f}M", ha="center", va="bottom")
    ax2.set_title("Numero de parametros")

    plt.suptitle("CNN vs MLP")
    plt.tight_layout()
    plt.savefig(caminho, dpi=130)
    plt.close()


# =============================================================================
# 5) PIPELINE PRINCIPAL
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 70)
    print("Projeto 5 - CNN | Classificacao CIFAR-10 | LSTM? nao: Conv!")
    print(f"Dispositivo: {DEVICE}")
    print("=" * 70)

    # (A) Dados.
    dl_treino, dl_val, dl_teste = preparar_dados(batch_size=128, frac_val=0.1)
    plot_amostras(dl_teste, os.path.join(FIG_DIR, "01_amostras.png"))

    # (B) Eu treino as 6 topologias de CNN e meco a acuracia de VALIDACAO.
    topologias = definir_topologias()
    resultados = {}   # nome -> dict com val_acc, params, hist, modelo
    print("\n" + "-" * 70)
    print(f"Treinando {len(topologias)} topologias de CNN")
    print("-" * 70)
    for nome, cfg in topologias.items():
        torch.manual_seed(SEED)
        modelo = CNN(**cfg)
        n_par = contar_parametros(modelo)
        print(f"\n{nome}  ({n_par:,} parametros)")
        hist = treinar(modelo, dl_treino, dl_val, lr=1e-3,
                       max_epocas=30, paciencia=6, verbose=True)
        print(f"  -> melhor val_acc = {hist['melhor_val_acc']*100:.2f}%")
        resultados[nome] = dict(val_acc=hist["melhor_val_acc"], params=n_par,
                                hist=hist, modelo=modelo, cfg=cfg)

    plot_comparativo_topologias(
        resultados, os.path.join(FIG_DIR, "02_comparativo_topologias.png"))

    # (C) Eu escolho as DUAS melhores topologias (top-2) pela validacao.
    ordenadas = sorted(resultados.items(),
                       key=lambda kv: kv[1]["val_acc"], reverse=True)
    top2 = ordenadas[:2]
    print("\n" + "=" * 70)
    print("TOP-2 topologias (por acuracia de validacao):")
    for nome, r in top2:
        print(f"  {nome}: val_acc={r['val_acc']*100:.2f}% "
              f"| {r['params']:,} parametros")

    # (D) Curvas de aprendizagem e matriz de confusao (no TESTE) do top-2.
    hists_top2 = {nome: r["hist"] for nome, r in top2}
    plot_curvas(hists_top2, os.path.join(FIG_DIR, "03_curvas_top2.png"))

    print("\nAvaliacao do top-2 no conjunto de TESTE:")
    acc_teste_top2 = {}
    for i, (nome, r) in enumerate(top2, start=1):
        y_true, y_pred = prever_tudo(r["modelo"], dl_teste)
        acc = accuracy_score(y_true, y_pred)
        acc_teste_top2[nome] = acc
        print(f"  {nome}: acuracia de teste = {acc*100:.2f}%")
        plot_matriz_confusao(
            y_true, y_pred,
            f"Matriz de confusao - {nome} (teste, acc={acc*100:.1f}%)",
            os.path.join(FIG_DIR, f"04_matriz_confusao_top{i}.png"))

    # (E) Diferenca entre os dois melhores (top-2): eu comparo acuracia,
    #     parametros e onde eles divergem nas previsoes.
    (n1, r1), (n2, r2) = top2
    yt1, yp1 = prever_tudo(r1["modelo"], dl_teste)
    _, yp2 = prever_tudo(r2["modelo"], dl_teste)
    concordancia = np.mean(yp1 == yp2) * 100
    print("\n" + "-" * 70)
    print(f"Diferenca entre o top-2 ({n1} vs {n2}):")
    print(f"  acuracia teste: {acc_teste_top2[n1]*100:.2f}% vs "
          f"{acc_teste_top2[n2]*100:.2f}%")
    print(f"  parametros:     {r1['params']:,} vs {r2['params']:,}")
    print(f"  concordancia nas previsoes: {concordancia:.1f}% "
          f"(os dois preveem a mesma classe)")

    # (F) MLP de comparacao: eu treino uma MLP e comparo com a MELHOR CNN.
    print("\n" + "=" * 70)
    print("Treinando MLP para comparar com a CNN")
    print("=" * 70)
    torch.manual_seed(SEED)
    mlp = MLP(oculta=512, dropout=0.2)
    n_par_mlp = contar_parametros(mlp)
    print(f"MLP ({n_par_mlp:,} parametros)")
    treinar(mlp, dl_treino, dl_val, lr=1e-3, max_epocas=30, paciencia=6, verbose=True)
    y_true_mlp, y_pred_mlp = prever_tudo(mlp, dl_teste)
    acc_mlp = accuracy_score(y_true_mlp, y_pred_mlp)
    print(f"  -> acuracia de teste da MLP = {acc_mlp*100:.2f}%")

    melhor_cnn_nome, melhor_cnn = top2[0]
    res_cnn = dict(acc=acc_teste_top2[melhor_cnn_nome],
                   params=melhor_cnn["params"])
    res_mlp = dict(acc=acc_mlp, params=n_par_mlp)
    plot_cnn_vs_mlp(res_cnn, res_mlp,
                    os.path.join(FIG_DIR, "05_cnn_vs_mlp.png"))

    # (G) Resumo final que eu copio para o relatorio.
    print("\n" + "=" * 70)
    print("RESUMO FINAL")
    print("=" * 70)
    print(f"{'topologia':<20}{'val_acc(%)':>12}{'parametros':>14}")
    for nome, r in ordenadas:
        print(f"{nome:<20}{r['val_acc']*100:>12.2f}{r['params']:>14,}")
    print("-" * 46)
    print(f"{'MLP':<20}{'-':>12}{n_par_mlp:>14,}")
    print("\nComparacao final (conjunto de teste):")
    print(f"  melhor CNN ({melhor_cnn_nome}): "
          f"acc={res_cnn['acc']*100:.2f}% | {res_cnn['params']:,} parametros")
    print(f"  MLP: acc={acc_mlp*100:.2f}% | {n_par_mlp:,} parametros")
    fator = n_par_mlp / res_cnn["params"] if res_cnn["params"] else 0
    print(f"  -> a MLP tem {fator:.1f}x os parametros da melhor CNN")

    print("\n" + "=" * 70)
    print(f"Figuras salvas em: {os.path.abspath(FIG_DIR)}/")
    for nome in ["01_amostras.png", "02_comparativo_topologias.png",
                 "03_curvas_top2.png", "04_matriz_confusao_top1.png",
                 "04_matriz_confusao_top2.png", "05_cnn_vs_mlp.png"]:
        print(f"  - {nome}")
    print(f"Tempo total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
