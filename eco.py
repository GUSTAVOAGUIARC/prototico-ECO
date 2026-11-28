"""
ECO - PROTÓTIPO (DADOS 100% FICTÍCIOS)
Lê reclamações de DUAS fontes (e-mails .csv/.eml-like e planilha .xlsx),
classifica por setor responsável com Machine Learning (TF-IDF + Regressão
Logística) e gera um painel (PNG) + um resumo por setor.
"""
import random, os, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

random.seed(7); np.random.seed(7)
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- 1. DADOS FICTÍCIOS
TEMPLATES = {
    "Financeiro": [
        "Fui cobrado duas vezes pelo mesmo curso e quero o estorno",
        "Pedi reembolso há {n} dias e até agora nada do dinheiro voltar",
        "A nota fiscal da minha compra não chegou, preciso para a empresa",
        "O valor cobrado no cartão está diferente do preço que apareceu no checkout",
        "Meu reembolso foi aprovado mas o valor não caiu na conta",
        "Cobrança em duplicidade na fatura, preciso de estorno urgente",
    ],
    "Operações / Produtores": [
        "O produtor não entregou o acesso ao conteúdo que comprei",
        "Comprei um produto físico e o pedido está atrasado há {n} dias",
        "O produtor mudou a política de entrega e ninguém me avisou",
        "O curso comprado foi tirado do ar pelo produtor sem aviso",
        "Código de rastreio não atualiza e a entrega está parada",
        "Produtor não responde minhas mensagens sobre o material",
    ],
    "Produto / Tecnologia": [
        "O aplicativo fecha sozinho quando tento abrir a aula",
        "Não consigo fazer login, a senha nova não funciona",
        "O vídeo trava e não carrega na área de membros",
        "Sugestão: seria bom ter modo escuro e baixar aulas offline",
        "O site dá erro na hora de finalizar a compra com pix",
        "A página de pagamento não abre no celular",
    ],
    "Atendimento": [
        "Abri chamado há {n} dias e ninguém respondeu",
        "O atendimento me transferiu três vezes e não resolveu",
        "Fui mal atendido no chat, resposta automática sem sentido",
        "Não consigo falar com um atendente humano",
        "Pedi retorno por telefone e nunca me ligaram",
        "Respostas do suporte demoram demais e são genéricas",
    ],
    "Segurança / Fraude": [
        "Apareceu uma compra que eu não fiz na minha conta",
        "Acho que é golpe, o anúncio prometia algo que não existe",
        "Recebi e-mail suspeito pedindo minha senha em nome da plataforma",
        "Alguém acessou minha conta e alterou meus dados",
        "Produto falso vendido na plataforma, quero denunciar",
        "Cobrança de assinatura que nunca contratei",
    ],
}
SETORES = list(TEMPLATES)
FILLERS = ["", ". Por favor, ajudem.", ". Estou muito insatisfeito.", ". Já é a segunda vez.",
           ". Aguardo retorno.", ". Isso é inaceitável."]

def make_text(setor):
    t = random.choice(TEMPLATES[setor]).format(n=random.randint(3, 20))
    return t + random.choice(FILLERS)


# Frases NOVAS (paráfrases e textos mais bagunçados) usadas só nas fontes recebidas.
# O modelo NUNCA viu estas frases no treino -> o acerto medido é mais realista.
TEST_TEMPLATES = {
    "Financeiro": [
        "Meu dinheiro ainda não voltou depois do cancelamento, quando vai cair?",
        "Veio cobrança repetida no meu cartão, preciso do valor de volta",
        "Preciso da nota fiscal para declarar, não recebi por e-mail",
        "Paguei um valor e na fatura veio outro, isso está errado",
        "Pedi o estorno e a plataforma não devolveu o pagamento",
    ],
    "Operações / Produtores": [
        "Paguei e o vendedor sumiu, não recebi o material nem resposta",
        "Minha encomenda está atrasada e o rastreio parou no mesmo lugar",
        "O criador do curso trocou as regras de envio sem comunicar os compradores",
        "O conteúdo que comprei não está mais disponível",
        "O produtor ignora meus pedidos sobre o produto",
    ],
    "Produto / Tecnologia": [
        "O app trava toda hora quando abro as aulas",
        "Tento entrar na conta e dá erro mesmo com a senha certa",
        "As aulas em vídeo não carregam direito",
        "Poderiam colocar tema escuro e opção de assistir sem internet",
        "Ao pagar com pix a página dá erro e a compra não finaliza",
    ],
    "Atendimento": [
        "Ninguém do suporte me respondeu até agora, já faz dias",
        "O chat me mandou de um atendente para outro sem resolver nada",
        "Só recebo respostas de robô, quero falar com uma pessoa",
        "Pedi para me ligarem e nunca ligaram",
        "O suporte é lento e responde sempre a mesma coisa",
    ],
    "Segurança / Fraude": [
        "Tem uma compra na minha conta que não reconheço",
        "O anúncio parece golpe, o produto prometido não existe",
        "Chegou um e-mail estranho pedindo dados da minha conta",
        "Mudaram meu e-mail cadastrado e não fui eu",
        "Estão me cobrando uma assinatura que não assinei",
    ],
}
# mensagens curtas/ambíguas (realistas): o modelo deve ter pouca confiança
AMBIGUAS = [("Péssima experiência, nada funciona", None),
            ("Quero resolver isso logo", None),
            ("Não gostei, estou decepcionado", None)]

def make_test_text(setor):
    return random.choice(TEST_TEMPLATES[setor]) + random.choice(FILLERS)

# --- conjunto de TREINO (histórico fictício já rotulado por humanos)
train = pd.DataFrame([(make_text(s), s) for s in SETORES for _ in range(60)],
                     columns=["texto", "setor"])

# --- FONTE 1: e-mails recebidos (fictício)
n_email, n_plan = 45, 55
emails = []
for i in range(n_email):
    s = random.choices(SETORES, weights=[3, 3, 2, 2, 1])[0]
    emails.append({"id": f"EM-{i+1:03d}", "fonte": "E-mail",
                   "assunto": "Reclamação", "texto": make_test_text(s), "setor_real": s})
df_email = pd.DataFrame(emails)
df_email[["id", "fonte", "assunto", "texto"]].to_csv(f"{OUT}/fonte1_emails_ficticios.csv", index=False)

# --- FONTE 2: planilha de tickets (fictícia)
tickets = []
for i in range(n_plan):
    s = random.choices(SETORES, weights=[2, 3, 3, 3, 1])[0]
    tickets.append({"id": f"TK-{i+1:03d}", "fonte": "Planilha de tickets",
                    "canal": random.choice(["Chat", "Formulário", "Rede social"]),
                    "texto": make_test_text(s), "setor_real": s})
df_plan = pd.DataFrame(tickets)
df_plan[["id", "fonte", "canal", "texto"]].to_excel(f"{OUT}/fonte2_planilha_tickets_ficticia.xlsx", index=False)

# ---------------------------------------------------------------- 2. LEITURA DAS DUAS FONTES
a = pd.read_csv(f"{OUT}/fonte1_emails_ficticios.csv")
b = pd.read_excel(f"{OUT}/fonte2_planilha_tickets_ficticia.xlsx")
inbox = pd.concat([a[["id", "fonte", "texto"]], b[["id", "fonte", "texto"]]], ignore_index=True)
inbox["setor_real"] = list(df_email["setor_real"]) + list(df_plan["setor_real"])  # só p/ medir acerto

# ---------------------------------------------------------------- 3. MACHINE LEARNING
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
    LogisticRegression(max_iter=1000),
)
model.fit(train["texto"], train["setor"])
proba = model.predict_proba(inbox["texto"])
inbox["setor_previsto"] = model.classes_[proba.argmax(axis=1)]
inbox["confianca"] = proba.max(axis=1)
inbox["revisar_humano"] = inbox["confianca"] < 0.30   # baixa confiança → pessoa revisa
acc = accuracy_score(inbox["setor_real"], inbox["setor_previsto"])
auto = inbox[~inbox["revisar_humano"]]
acc_auto = accuracy_score(auto["setor_real"], auto["setor_previsto"])
print(f"Itens: {len(inbox)} | acerto geral: {acc:.0%} | acerto nos automáticos: {acc_auto:.0%} | para revisão humana: {inbox['revisar_humano'].sum()}")

inbox.to_csv(f"{OUT}/resultado_classificado.csv", index=False)

# ---------------------------------------------------------------- 4. ENVIO POR SETOR (simulado)
os.makedirs(f"{OUT}/envios_por_setor", exist_ok=True)
inbox[inbox.revisar_humano].to_csv(f"{OUT}/envios_por_setor/para_REVISAO_HUMANA.csv", index=False)
for s, g in inbox[~inbox.revisar_humano].groupby("setor_previsto"):
    nome = s.replace(" / ", "-").replace(" ", "_")
    with open(f"{OUT}/envios_por_setor/para_{nome}.txt", "w", encoding="utf-8") as f:
        f.write(f"[PROTÓTIPO - DADOS FICTÍCIOS] Resumo automático para: {s}\n")
        f.write(f"Itens recebidos: {len(g)} (e-mail: {(g.fonte=='E-mail').sum()}, "
                f"planilha: {(g.fonte!='E-mail').sum()})\n\n")
        for _, r in g.head(5).iterrows():
            f.write(f"- ({r.id}, conf. {r.confianca:.0%}) {r.texto}\n")

# ---------------------------------------------------------------- 5. PAINEL (PNG)
cores = {"Financeiro": "#2E7D32", "Operações / Produtores": "#E65100",
         "Produto / Tecnologia": "#1565C0", "Atendimento": "#6A1B9A",
         "Segurança / Fraude": "#C62828"}
cont = inbox[~inbox["revisar_humano"]].groupby(["setor_previsto", "fonte"]).size().unstack(fill_value=0)
cont = cont.reindex(SETORES).fillna(0).astype(int)
for c in ["E-mail", "Planilha de tickets"]:
    if c not in cont: cont[c] = 0
cont["total"] = cont["E-mail"] + cont["Planilha de tickets"]

fig = plt.figure(figsize=(14, 8.5), dpi=150, facecolor="white")
fig.patch.set_facecolor("white")

# faixa de aviso
fig.text(0.5, 0.965, "PROTÓTIPO • DADOS FICTÍCIOS • NÃO REPRESENTAM CLIENTES REAIS DA YOUSHOP",
         ha="center", va="center", fontsize=12, color="white", fontweight="bold",
         bbox=dict(boxstyle="square,pad=0.5", fc="#C62828", ec="none"))
fig.text(0.04, 0.905, "Eco — painel automático por setor", fontsize=20, fontweight="bold", color="#1B1B1B")
fig.text(0.04, 0.875,
         f"{len(inbox)} mensagens lidas de 2 fontes (e-mail + planilha) • classificadas por Machine Learning • "
         f"{len(auto)} enviadas automaticamente (acerto {acc_auto:.0%}) • {inbox['revisar_humano'].sum()} com baixa confiança vão para revisão humana",
         fontsize=10.5, color="#444")

# gráfico de barras empilhadas
ax = fig.add_axes([0.19, 0.40, 0.29, 0.42])
y = np.arange(len(SETORES))[::-1]
ax.barh(y, cont["E-mail"], color="#4C78A8", label="E-mail")
ax.barh(y, cont["Planilha de tickets"], left=cont["E-mail"], color="#F2A93B", label="Planilha")
for yi, tot in zip(y, cont["total"]):
    ax.text(tot + 0.5, yi, str(tot), va="center", fontsize=11, fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(SETORES, fontsize=10.5)
ax.set_xlabel("Mensagens encaminhadas", fontsize=10)
ax.set_title("Mensagens enviadas automaticamente a cada setor", fontsize=12, loc="left", fontweight="bold")
ax.legend(frameon=False, loc="lower right")
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)

# tabela setor x principal assunto
ax2 = fig.add_axes([0.52, 0.12, 0.45, 0.70]); ax2.axis("off")
ax2.set_title("O que cada setor recebeu (exemplo mais confiável)", fontsize=12, loc="left", fontweight="bold")
yy = 0.93
for s in SETORES:
    g = inbox[(inbox.setor_previsto == s) & (~inbox.revisar_humano)].sort_values("confianca", ascending=False)
    ax2.add_patch(plt.Rectangle((0, yy - 0.125), 0.012, 0.115, color=cores[s], transform=ax2.transAxes))
    ax2.text(0.03, yy - 0.015, f"{s}  →  {len(g)} itens", fontsize=11, fontweight="bold",
             va="top", transform=ax2.transAxes, color=cores[s])
    ex = textwrap.fill("“" + g.iloc[0].texto + "”", 62) if len(g) else "—"
    ax2.text(0.03, yy - 0.05, ex, fontsize=9.5, va="top", transform=ax2.transAxes, color="#333")
    yy -= 0.19

# caixa de limites
fig.text(0.06, 0.28,
         "Limites deste protótipo\n"
         "• Dados e textos inventados; modelo treinado em exemplos simples.\n"
         "• Em produção: dados reais, LGPD e revisão humana nos casos incertos.\n"
         "• A IA sugere o setor; quem decide é a equipe.",
         fontsize=10, va="top", color="#333",
         bbox=dict(boxstyle="round,pad=0.6", fc="#FFF4E5", ec="#E65100"))

fig.text(0.5, 0.02, "PROTÓTIPO DE DEMONSTRAÇÃO — dados fictícios", ha="center", fontsize=9, color="#999")
fig.savefig(f"{OUT}/print_prototipo_eco.png")
print("Painel salvo.")
