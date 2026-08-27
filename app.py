import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================================

st.set_page_config(
    page_title="Sistema de Alerta Precoce",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# TÍTULO
# ============================================================

st.title("🎓 Sistema de Alerta Precoce")
st.subheader("Risco de Retenção Escolar")

st.write(
    "Sistema baseado no projeto acadêmico de análise "
    "do risco de retenção escolar."
)


# ============================================================
# FUNÇÃO PARA PREPARAR OS DADOS
# ============================================================

def preparar_dados(df):

    df = df.copy()

    colunas_necessarias = [
        "nota1",
        "nota2",
        "nota3",
        "frequencia",
        "atrasos",
        "participacao",
        "passou_ano_anterior"
    ]

    faltantes = [
        coluna
        for coluna in colunas_necessarias
        if coluna not in df.columns
    ]

    if faltantes:

        raise ValueError(
            "A base não possui as seguintes colunas: "
            + ", ".join(faltantes)
        )

    # Converter valores para números

    for coluna in colunas_necessarias:

        df[coluna] = pd.to_numeric(
            df[coluna],
            errors="coerce"
        )

    # Remover registros incompletos

    df = df.dropna(
        subset=colunas_necessarias
    ).copy()

    # ========================================================
    # MÉDIA DAS NOTAS
    # ========================================================

    df["media_notas"] = (
        df["nota1"]
        + df["nota2"]
        + df["nota3"]
    ) / 3

    # ========================================================
    # DEFINIÇÃO DO ALVO
    # ========================================================

    df["aprovado"] = (
        (df["media_notas"] >= 6.0)
        &
        (df["frequencia"] >= 75.0)
    ).astype(int)

    # ========================================================
    # RUÍDO DE 5%
    # ========================================================

    noise_idx = df.sample(
        frac=0.05,
        random_state=42
    ).index

    df.loc[
        noise_idx,
        "aprovado"
    ] = (
        1 -
        df.loc[
            noise_idx,
            "aprovado"
        ]
    )

    return df


# ============================================================
# UPLOAD DO CSV
# ============================================================

st.sidebar.header("📂 Carregar dados")

arquivo = st.sidebar.file_uploader(
    "Selecione sua base CSV",
    type=["csv"]
)


# ============================================================
# CASO NENHUM ARQUIVO TENHA SIDO ENVIADO
# ============================================================

if arquivo is None:

    st.info(
        "👈 Envie o arquivo CSV usando o botão "
        "na barra lateral."
    )

    st.markdown("""
    ### Como utilizar

    **1.** Clique em "Browse files" ou "Procurar arquivos".

    **2.** Escolha sua base CSV.

    **3.** Aguarde o carregamento.

    **4.** O sistema irá analisar os dados.

    **5.** Utilize as abas para visualizar os resultados.

    ### Colunas esperadas

    - nota1
    - nota2
    - nota3
    - frequencia
    - atrasos
    - participacao
    - passou_ano_anterior
    """)

    st.stop()


# ============================================================
# LEITURA DA BASE
# ============================================================

try:

    df = pd.read_csv(arquivo)

    df = preparar_dados(df)

except Exception as erro:

    st.error(
        f"Não foi possível processar a base: {erro}"
    )

    st.stop()


# ============================================================
# VARIÁVEIS UTILIZADAS PELA IA
# ============================================================

features = [
    "media_notas",
    "frequencia",
    "atrasos",
    "participacao",
    "passou_ano_anterior"
]


X = df[features]

y = df["aprovado"]


# ============================================================
# DIVISÃO DOS DADOS
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.25,

    random_state=42,

    stratify=y
)


# ============================================================
# MODELO
# ============================================================

model = DecisionTreeClassifier(

    max_depth=3,

    random_state=42
)


# ============================================================
# TREINAMENTO
# ============================================================

model.fit(
    X_train,
    y_train
)


# ============================================================
# PREVISÕES
# ============================================================

y_pred = model.predict(
    X_test
)


# ============================================================
# ACURÁCIA
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


# ============================================================
# ABAS DO SISTEMA
# ============================================================

aba_dashboard, aba_ia, aba_previsao, aba_dados = st.tabs(

    [
        "📊 Dashboard",
        "🤖 Inteligência Artificial",
        "🔮 Prever aluno",
        "📋 Dados"
    ]

)


# ============================================================
# DASHBOARD
# ============================================================

with aba_dashboard:

    st.header(
        "📊 Dashboard educacional"
    )

    quantidade_alunos = len(df)

    media_geral = df[
        "media_notas"
    ].mean()

    quantidade_aprovados = (
        df["aprovado"] == 1
    ).sum()

    quantidade_risco = (
        df["aprovado"] == 0
    ).sum()


    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "👥 Alunos",
        quantidade_alunos
    )


    col2.metric(
        "📈 Média geral",
        f"{media_geral:.2f}"
    )


    col3.metric(
        "✅ Aprovados",
        quantidade_aprovados
    )


    col4.metric(
        "⚠️ Em risco",
        quantidade_risco
    )


    st.divider()


    # ========================================================
    # GRÁFICO DE NOTAS
    # ========================================================

    col1, col2 = st.columns(2)


    with col1:

        st.subheader(
            "📈 Distribuição das médias"
        )

        fig, ax = plt.subplots()

        ax.hist(
            df["media_notas"],
            bins=12
        )

        ax.set_xlabel(
            "Média das notas"
        )

        ax.set_ylabel(
            "Quantidade de alunos"
        )

        st.pyplot(fig)

        plt.close(fig)


    # ========================================================
    # SITUAÇÃO
    # ========================================================

    with col2:

        st.subheader(
            "📊 Situação dos alunos"
        )

        situacao = (

            df["aprovado"]
            .map({
                0: "Em risco",
                1: "Aprovado"
            })
            .value_counts()

        )

        st.bar_chart(
            situacao
        )


    # ========================================================
    # FREQUÊNCIA X NOTA
    # ========================================================

    st.subheader(
        "📚 Frequência x Média"
    )

    st.scatter_chart(
        df,
        x="frequencia",
        y="media_notas"
    )


# ============================================================
# INTELIGÊNCIA ARTIFICIAL
# ============================================================

with aba_ia:

    st.header(
        "🤖 Inteligência Artificial"
    )


    st.metric(
        "🎯 Acurácia do modelo",
        f"{accuracy * 100:.1f}%"
    )


    st.write(
        "Modelo utilizado: "
        "**Árvore de Decisão** "
        "com profundidade máxima igual a 3."
    )


    # ========================================================
    # MATRIZ DE CONFUSÃO
    # ========================================================

    st.subheader(
        "📊 Matriz de Confusão"
    )


    matriz = confusion_matrix(
        y_test,
        y_pred
    )


    fig, ax = plt.subplots()


    ax.imshow(
        matriz
    )


    ax.set_xlabel(
        "Previsão"
    )


    ax.set_ylabel(
        "Valor real"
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


    # ========================================================
    # RELATÓRIO
    # ========================================================

    st.subheader(
        "📋 Relatório de classificação"
    )


    relatorio = classification_report(

        y_test,

        y_pred,

        target_names=[
            "Em risco",
            "Aprovado"
        ],

        output_dict=True
    )


    relatorio_df = pd.DataFrame(
        relatorio
    ).transpose()


    st.dataframe(
        relatorio_df.round(3)
    )


    # ========================================================
    # IMPORTÂNCIA DAS VARIÁVEIS
    # ========================================================

    st.subheader(
        "📌 Importância das variáveis"
    )


    importancia = pd.DataFrame({

        "Variável": features,

        "Importância":
        model.feature_importances_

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


    # ========================================================
    # ÁRVORE
    # ========================================================

    st.subheader(
        "🌳 Árvore de decisão"
    )


    fig, ax = plt.subplots(
        figsize=(16, 8)
    )


    plot_tree(

        model,

        feature_names=features,

        class_names=[
            "Em risco",
            "Aprovado"
        ],

        filled=True,

        ax=ax
    )


    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# PREVISÃO DE UM NOVO ALUNO
# ============================================================

with aba_previsao:

    st.header(
        "🔮 Previsão de um novo aluno"
    )


    st.write(
        "Digite as informações do aluno "
        "para que o modelo faça uma classificação."
    )


    col1, col2, col3 = st.columns(3)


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
            "Quantidade de atrasos",
            min_value=0,
            max_value=100,
            value=3
        )


        participacao = st.number_input(
            "Participação (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
            step=0.1
        )


    with col3:

        passou = st.selectbox(

            "Passou no ano anterior?",

            [0, 1],

            format_func=lambda x:
                "Sim" if x == 1 else "Não"

        )


    media = (
        nota1 +
        nota2 +
        nota3
    ) / 3


    entrada = pd.DataFrame({

        "media_notas": [media],

        "frequencia": [frequencia],

        "atrasos": [atrasos],

        "participacao": [participacao],

        "passou_ano_anterior": [passou]

    })


    if st.button(
        "🔍 Analisar aluno",
        type="primary"
    ):

        previsao = int(
            model.predict(
                entrada
            )[0]
        )


        probabilidade = float(

            model.predict_proba(
                entrada
            )[0, 1]

        )


        st.divider()


        st.metric(
            "📈 Média do aluno",
            f"{media:.2f}"
        )


        st.metric(
            "🎯 Chance estimada de aprovação",
            f"{probabilidade * 100:.1f}%"
        )


        if previsao == 1:

            st.success(
                "😀 A IA classificou o aluno como **APROVADO**."
            )

        else:

            st.warning(
                "⚠️ A IA identificou **RISCO DE RETENÇÃO**."
            )


# ============================================================
# DADOS
# ============================================================

with aba_dados:

    st.header(
        "📋 Dados utilizados"
    )


    filtro = st.selectbox(

        "Filtrar situação",

        [
            "Todos",
            "Aprovados",
            "Em risco"
        ]

    )


    visualizar = df.copy()


    visualizar["situação"] = (

        visualizar["aprovado"]

        .map({
            0: "Em risco",
            1: "Aprovado"
        })

    )


    if filtro == "Aprovados":

        visualizar = visualizar[
            visualizar["aprovado"] == 1
        ]


    elif filtro == "Em risco":

        visualizar = visualizar[
            visualizar["aprovado"] == 0
        ]


    st.dataframe(
        visualizar,
        use_container_width=True
    )


    # ========================================================
    # DOWNLOAD
    # ========================================================

    csv = visualizar.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(

        "📥 Baixar resultados em CSV",

        data=csv,

        file_name=
        "resultados_alerta_precoce.csv",

        mime="text/csv"

    )


# ============================================================
# RODAPÉ
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "🎓 Sistema de Alerta Precoce"
)

st.sidebar.caption(
    "Projeto acadêmico"
)
