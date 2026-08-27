import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =====================================================
# CONFIGURAÇÃO
# =====================================================

st.set_page_config(
    page_title="Sistema de Alerta Precoce",
    page_icon="🎓",
    layout="wide"
)


# =====================================================
# TÍTULO
# =====================================================

st.title("🎓 Sistema de Alerta Precoce")
st.subheader("Risco de Retenção Escolar")

st.write(
    "Aplicativo de análise educacional baseado "
    "em Inteligência Artificial."
)


# =====================================================
# UPLOAD DA BASE
# =====================================================

st.sidebar.header("📂 Carregar base de dados")

arquivo = st.sidebar.file_uploader(
    "Selecione o arquivo CSV",
    type=["csv"]
)


# =====================================================
# SE NÃO CARREGAR ARQUIVO
# =====================================================

if arquivo is None:

    st.info(
        "👈 Para começar, envie sua base CSV "
        "usando o botão na barra lateral."
    )

    st.markdown("""
    ### 📚 Como funciona

    Este sistema analisa os dados educacionais dos alunos
    e utiliza Inteligência Artificial para identificar
    alunos aprovados ou em risco de retenção.

    ### Variáveis utilizadas

    - Nota 1
    - Nota 2
    - Nota 3
    - Frequência
    - Atrasos
    - Participação
    - Aprovação no ano anterior
    """)

    st.stop()


# =====================================================
# CARREGAR CSV
# =====================================================

try:

    dados = pd.read_csv(arquivo)

except Exception as erro:

    st.error(
        f"Erro ao carregar o arquivo: {erro}"
    )

    st.stop()


# =====================================================
# VERIFICAR COLUNAS
# =====================================================

colunas_necessarias = [
    "nota1",
    "nota2",
    "nota3",
    "frequencia",
    "atrasos",
    "participacao",
    "passou_ano_anterior"
]


colunas_faltantes = [
    coluna
    for coluna in colunas_necessarias
    if coluna not in dados.columns
]


if colunas_faltantes:

    st.error(
        "A base não possui estas colunas: "
        + ", ".join(colunas_faltantes)
    )

    st.stop()


# =====================================================
# TRANSFORMAR COLUNAS EM NÚMEROS
# =====================================================

for coluna in colunas_necessarias:

    dados[coluna] = pd.to_numeric(
        dados[coluna],
        errors="coerce"
    )


# Remover valores vazios

dados = dados.dropna(
    subset=colunas_necessarias
)


# =====================================================
# CALCULAR MÉDIA
# =====================================================

dados["media_notas"] = (

    dados["nota1"]
    + dados["nota2"]
    + dados["nota3"]

) / 3


# =====================================================
# CRIAR VARIÁVEL ALVO
# =====================================================

dados["aprovado"] = (

    (dados["media_notas"] >= 6.0)
    &
    (dados["frequencia"] >= 75.0)

).astype(int)


# =====================================================
# VARIÁVEIS DA INTELIGÊNCIA ARTIFICIAL
# =====================================================

variaveis = [

    "media_notas",
    "frequencia",
    "atrasos",
    "participacao",
    "passou_ano_anterior"

]


X = dados[variaveis]

y = dados["aprovado"]


# =====================================================
# DIVISÃO DOS DADOS
# =====================================================

X_treino, X_teste, y_treino, y_teste = train_test_split(

    X,
    y,

    test_size=0.25,

    random_state=42,

    stratify=y

)


# =====================================================
# CRIAR MODELO
# =====================================================

modelo = DecisionTreeClassifier(

    max_depth=3,

    random_state=42

)


# =====================================================
# TREINAR MODELO
# =====================================================

modelo.fit(

    X_treino,
    y_treino

)


# =====================================================
# FAZER PREVISÕES
# =====================================================

previsoes = modelo.predict(
    X_teste
)


# =====================================================
# ACURÁCIA
# =====================================================

acuracia = accuracy_score(

    y_teste,
    previsoes

)


# =====================================================
# ABAS
# =====================================================

aba1, aba2, aba3, aba4 = st.tabs(

    [
        "📊 Dashboard",
        "🤖 Inteligência Artificial",
        "🔮 Prever aluno",
        "📋 Dados"
    ]

)


# =====================================================
# DASHBOARD
# =====================================================

with aba1:

    st.header(
        "📊 Dashboard educacional"
    )


    total_alunos = len(dados)


    media_geral = dados[
        "media_notas"
    ].mean()


    aprovados = (
        dados["aprovado"] == 1
    ).sum()


    risco = (
        dados["aprovado"] == 0
    ).sum()


    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "👥 Total de alunos",
        total_alunos
    )


    col2.metric(
        "📈 Média geral",
        f"{media_geral:.2f}"
    )


    col3.metric(
        "✅ Aprovados",
        aprovados
    )


    col4.metric(
        "⚠️ Em risco",
        risco
    )


    st.divider()


    # =================================================
    # GRÁFICO DAS MÉDIAS
    # =================================================

    st.subheader(
        "📈 Distribuição das médias"
    )


    fig, ax = plt.subplots()


    ax.hist(
        dados["media_notas"],
        bins=10
    )


    ax.set_xlabel(
        "Média das notas"
    )


    ax.set_ylabel(
        "Quantidade de alunos"
    )


    st.pyplot(fig)


    plt.close(fig)


    # =================================================
    # SITUAÇÃO
    # =================================================

    st.subheader(
        "📊 Situação dos alunos"
    )


    situacao = (

        dados["aprovado"]

        .map({
            0: "Em risco",
            1: "Aprovado"
        })

        .value_counts()

    )


    st.bar_chart(
        situacao
    )


# =====================================================
# INTELIGÊNCIA ARTIFICIAL
# =====================================================

with aba2:

    st.header(
        "🤖 Inteligência Artificial"
    )


    st.metric(
        "🎯 Acurácia",
        f"{acuracia * 100:.2f}%"
    )


    st.write(
        "Modelo utilizado: "
        "**Árvore de Decisão**."
    )


    # =================================================
    # MATRIZ DE CONFUSÃO
    # =================================================

    st.subheader(
        "📊 Matriz de Confusão"
    )


    matriz = confusion_matrix(

        y_teste,
        previsoes

    )


    fig, ax = plt.subplots()


    ax.imshow(
        matriz
    )


    ax.set_xlabel(
        "Previsão"
    )


    ax.set_ylabel(
        "Real"
    )


    ax.set_xticks(
        [0, 1]
    )


    ax.set_yticks(
        [0, 1]
    )


    for i in range(2):

        for j in range(2):

            ax.text(

                j,
                i,

                matriz[i, j],

                ha="center",
                va="center"

            )


    st.pyplot(fig)


    plt.close(fig)


    # =================================================
    # RELATÓRIO
    # =================================================

    st.subheader(
        "📋 Relatório de classificação"
    )


    relatorio = classification_report(

        y_teste,

        previsoes,

        target_names=[
            "Em risco",
            "Aprovado"
        ],

        output_dict=True

    )


    st.dataframe(

        pd.DataFrame(
            relatorio
        ).transpose().round(3)

    )


    # =================================================
    # IMPORTÂNCIA DAS VARIÁVEIS
    # =================================================

    st.subheader(
        "📌 Importância das variáveis"
    )


    importancia = pd.DataFrame({

        "Variável": variaveis,

        "Importância":
            modelo.feature_importances_

    })


    importancia = importancia.sort_values(

        "Importância",

        ascending=False

    )


    st.bar_chart(

        importancia.set_index(
            "Variável"
        )

    )


    # =================================================
    # ÁRVORE
    # =================================================

    st.subheader(
        "🌳 Árvore de decisão"
    )


    fig, ax = plt.subplots(
        figsize=(15, 8)
    )


    plot_tree(

        modelo,

        feature_names=variaveis,

        class_names=[
            "Em risco",
            "Aprovado"
        ],

        filled=True,

        ax=ax

    )


    st.pyplot(fig)


    plt.close(fig)


# =====================================================
# PREVER UM NOVO ALUNO
# =====================================================

with aba3:

    st.header(
        "🔮 Previsão de um novo aluno"
    )


    st.write(
        "Informe os dados abaixo para "
        "a Inteligência Artificial realizar uma previsão."
    )


    col1, col2 = st.columns(2)


    with col1:

        nota1 = st.number_input(
            "Nota 1",
            min_value=0.0,
            max_value=10.0,
            value=6.0,
            step=0.1
        )


        nota2 = st.number_input(
            "Nota 2",
            min_value=0.0,
            max_value=10.0,
            value=6.0,
            step=0.1
        )


        nota3 = st.number_input(
            "Nota 3",
            min_value=0.0,
            max_value=10.0,
            value=6.0,
            step=0.1
        )


    with col2:

        frequencia = st.number_input(
            "Frequência (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=0.1
        )


        atrasos = st.number_input(
            "Atrasos",
            min_value=0,
            max_value=100,
            value=2
        )


        participacao = st.number_input(
            "Participação (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1
        )


    passou_ano_anterior = st.selectbox(

        "Passou no ano anterior?",

        [
            0,
            1
        ],

        format_func=lambda x:
            "Sim" if x == 1 else "Não"

    )


    media = (

        nota1
        + nota2
        + nota3

    ) / 3


    dados_aluno = pd.DataFrame({

        "media_notas": [media],

        "frequencia": [frequencia],

        "atrasos": [atrasos],

        "participacao": [participacao],

        "passou_ano_anterior":
            [passou_ano_anterior]

    })


    if st.button(
        "🔍 Analisar aluno"
    ):


        resultado = modelo.predict(
            dados_aluno
        )[0]


        probabilidade = modelo.predict_proba(
            dados_aluno
        )[0][1]


        st.divider()


        st.metric(
            "📈 Média",
            f"{media:.2f}"
        )


        st.metric(
            "🎯 Probabilidade de aprovação",
            f"{probabilidade * 100:.1f}%"
        )


        if resultado == 1:

            st.success(
                "😀 Resultado: APROVADO"
            )

        else:

            st.warning(
                "⚠️ Resultado: RISCO DE RETENÇÃO"
            )


# =====================================================
# DADOS
# =====================================================

with aba4:

    st.header(
        "📋 Base de dados"
    )


    st.write(
        f"A base possui {len(dados)} registros."
    )


    st.dataframe(
        dados,
        use_container_width=True
    )


    # =================================================
    # DOWNLOAD
    # =================================================

    csv = dados.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(

        "📥 Baixar resultados",

        data=csv,

        file_name=
        "resultados_alerta_precoce.csv",

        mime="text/csv"

    )


# =====================================================
# RODAPÉ
# =====================================================

st.sidebar.divider()

st.sidebar.write(
    "🎓 Sistema de Alerta Precoce"
)

st.sidebar.caption(
    "Projeto acadêmico"
)
