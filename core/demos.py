"""Bases de demonstração. As sintéticas são geradas com semente fixa e têm padrões conhecidos; as reais vêm com o scikit-learn."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _r(seed=42):
    return np.random.default_rng(seed)


def churn():
    r, n = _r(1), 1200
    antig = r.gamma(2, 18, n).clip(1, 120).round()
    contrato = r.choice(["Mensal", "Anual", "Bienal"], n, p=[.55, .27, .18])
    prod = r.poisson(1.2, n) + 1
    recl = r.poisson(0.6, n)
    premio = (22 + 14 * prod + r.normal(0, 9, n)).clip(12).round(2)
    digital = r.choice(["Sim", "Não"], n, p=[.6, .4])
    idade = r.normal(46, 14, n).clip(18, 88).round()
    canal = r.choice(["Agente", "Online", "Telefone", "Banco"], n, p=[.4, .3, .2, .1])
    z = -1.3 - .03 * antig + .75 * recl + 1.15 * (contrato == "Mensal") - .7 * (contrato == "Bienal") + .018 * (premio - 40) - .45 * (digital == "Sim") - .3 * (prod - 2)
    y = r.random(n) < 1 / (1 + np.exp(-z))
    d = pd.DataFrame({"cliente_id": np.arange(1, n + 1), "idade": idade, "antiguidade_meses": antig, "contrato": contrato, "canal": canal, "n_produtos": prod, "premio_mensal": premio, "reclamacoes_12m": recl, "app_digital": digital, "cancelou": np.where(y, "Sim", "Não")})
    d.loc[r.random(n) < .06, "idade"] = np.nan
    d.loc[r.random(n) < .03, "premio_mensal"] = np.nan
    return d


def casas():
    r, n = _r(2), 900
    zona = r.choice(["Centro", "Norte", "Sul", "Periferia"], n, p=[.25, .25, .2, .3])
    area = r.gamma(6, 17, n).clip(28, 320).round()
    quartos = (area / 38 + r.normal(0, .7, n)).round().clip(0, 6)
    idade = r.gamma(2, 14, n).clip(0, 110).round()
    metro = r.gamma(2, .7, n).clip(.05, 9).round(2)
    ce = r.choice(list("ABCDEF"), n, p=[.1, .2, .28, .22, .13, .07])
    base = pd.Series(zona).map({"Centro": 3900, "Norte": 2900, "Sul": 3200, "Periferia": 2100}).to_numpy()
    p = area ** .93 * base * (1 - .0035 * idade.clip(max=60)) * np.exp(-.045 * metro) * pd.Series(ce).map(dict(zip("ABCDEF", [1.12, 1.06, 1, .97, .93, .9]))).to_numpy() * np.exp(r.normal(0, .13, n))
    return pd.DataFrame({"zona": zona, "area_m2": area, "quartos": quartos, "idade_anos": idade, "dist_metro_km": metro, "elevador": r.choice(["Sim", "Não"], n), "classe_energetica": ce, "preco_eur": p.round(-2)})


def segmentos():
    r = _r(3)
    g = [(220, 24, 5, 900, 400, .75, 6), (260, 41, 7, 2600, 700, .25, 18), (160, 52, 8, 6800, 1500, .35, 42), (200, 67, 7, 1500, 450, .08, 22)]
    p = []
    for n, i, si, g_, sg, on, v in g:
        p.append(pd.DataFrame({"idade": r.normal(i, si, n).clip(18, 90).round(), "gasto_anual": r.normal(g_, sg, n).clip(50).round(), "visitas_ano": r.poisson(v, n), "pct_online": (100 * r.normal(on, .1, n)).clip(0, 100).round(), "itens_por_compra": r.gamma(3, g_ / 2600, n).clip(1).round(1)}))
    d = pd.concat(p).sample(frac=1, random_state=0).reset_index(drop=True)
    d.insert(0, "cliente_id", [f"C{i:04d}" for i in range(1, len(d) + 1)])
    d["regiao"] = r.choice(["Norte", "Centro", "Lisboa", "Sul"], len(d))
    return d


def cesto():
    r = _r(4)
    itens = {"Pão": .42, "Leite": .38, "Ovos": .2, "Manteiga": .12, "Café": .22, "Açúcar": .12, "Massa": .2, "Molho de tomate": .08, "Queijo": .18, "Vinho": .12, "Cerveja": .14, "Batatas fritas": .1, "Fraldas": .07, "Toalhitas": .04, "Iogurte": .2, "Fruta": .33}
    preco = dict(zip(itens, [1.2, .95, 2.3, 2.1, 3.9, 1.3, 1.1, 1.6, 3.4, 5.5, 4.8, 1.9, 11.5, 2.7, 2.2, 3.1]))
    regras = [("Pão", "Manteiga", .42), ("Massa", "Molho de tomate", .62), ("Café", "Açúcar", .4), ("Cerveja", "Batatas fritas", .5), ("Fraldas", "Toalhitas", .68), ("Queijo", "Vinho", .4)]
    cli = [f"C{i:03d}" for i in range(1, 261)]
    peso = r.pareto(1.6, 260) + .3
    datas = pd.date_range("2025-01-01", "2025-12-31")
    rows = []
    for t in range(1, 2201):
        b = {i for i, p in itens.items() if r.random() < p * .75}
        for a, c, p in regras:
            if a in b and r.random() < p:
                b.add(c)
        b = b or {"Pão"}
        c = r.choice(cli, p=peso / peso.sum())
        d = r.choice(datas)
        rows += [(f"F{t:05d}", c, d, i, int(1 + r.poisson(.4)), preco[i]) for i in sorted(b)]
    d = pd.DataFrame(rows, columns=["fatura", "cliente", "data", "produto", "quantidade", "preco_unit"])
    d["valor"] = (d.quantidade * d.preco_unit).round(2)
    return d


def vendas():
    r = _r(5)
    t = pd.date_range("2017-01-01", periods=108, freq="MS")
    i = np.arange(108)
    s = np.array([-.10, -.12, -.02, .0, .04, .08, .14, .12, .0, -.04, -.02, .06])
    v = (4200 + 31 * i) * (1 + s[i % 12]) * np.exp(r.normal(0, .035, 108))
    v[38:42] *= [.62, .55, .7, .84]
    return pd.DataFrame({"mes": t, "chamadas": v.round(), "campanha": (r.random(108) < .2).astype(int)})


def fraude():
    r, n = _r(6), 2500
    f = r.random(n) < .035
    val = np.where(f, r.lognormal(8.0, .8, n), r.lognormal(6.9, .75, n)).round(2)
    dias = np.where(f, r.exponential(45, n), r.exponential(420, n)).round().clip(0, 3000)
    ant = np.where(f, r.poisson(2.1, n), r.poisson(.5, n))
    hora = np.where(f & (r.random(n) < .6), r.integers(0, 6, n), r.integers(7, 23, n))
    return pd.DataFrame({"sinistro_id": np.arange(10001, 10001 + n), "valor_reclamado": val, "dias_desde_apolice": dias, "sinistros_anteriores": ant, "hora_ocorrencia": hora, "tipo": r.choice(["Automóvel", "Habitação", "Saúde", "Acidentes"], n, p=[.45, .2, .2, .15]),
                         "testemunhas": np.where(f, r.random(n) < .2, r.random(n) < .5).astype(int), "fraude": np.where(f, "Sim", "Não")})


def comentarios():
    r = _r(7)
    temas = {
        "Atendimento": (["O atendimento telefónico foi excelente e a operadora muito simpática", "Esperei quarenta minutos ao telefone e ninguém resolveu o problema", "A equipa de apoio foi rápida e muito atenciosa comigo", "Atendimento péssimo, a assistente foi antipática e desligou a chamada", "Fui bem atendido na chamada e fiquei esclarecido", "Linha de apoio sempre ocupada, atendimento lento e frustrante"], [1, 0, 1, 0, 1, 0]),
        "Sinistros": (["O processo do sinistro foi resolvido depressa e a oficina é ótima", "A peritagem do sinistro atrasou três semanas, uma demora inaceitável", "Recebi a indemnização do sinistro em poucos dias, recomendo", "O sinistro continua por resolver e a oficina não recebeu autorização", "Peritagem clara e justa, fiquei satisfeito com a indemnização", "Recusaram o sinistro sem explicação, muito mau serviço"], [1, 0, 1, 0, 1, 0]),
        "Preço": (["O preço da apólice é justo e o desconto foi excelente", "O prémio da apólice aumentou imenso sem aviso, muito caro", "Boa relação entre preço e cobertura, contente com a apólice", "Preço exagerado e cobertura fraca, vou cancelar a apólice", "Consegui um bom desconto na renovação da apólice", "Cobraram o prémio duas vezes, um erro grave na fatura"], [1, 0, 1, 0, 1, 0]),
        "Aplicação": (["A aplicação é fácil de usar e muito útil no telemóvel", "A aplicação bloqueia sempre no login e dá erro", "Gostei da nova aplicação, simples e rápida para consultar documentos", "Não consigo entrar na aplicação, a palavra-passe falha sempre", "O site e a aplicação estão mais claros, boa melhoria", "Site confuso e lento, a aplicação perdeu os meus documentos"], [1, 0, 1, 0, 1, 0])}
    fim = ["", " Obrigado.", " Cliente há vários anos.", " Espero que mantenham.", " Aconteceu esta semana.", " Já tinha falado disto antes.", " Vou contar aos meus amigos."]
    rows = []
    for i in range(360):
        t = r.choice(list(temas))
        fr, s = temas[t]
        j = r.integers(len(fr))
        k = r.choice([m for m in range(len(fr)) if s[m] == s[j]])
        txt = fr[j] + "." + (" " + fr[k] + "." if k != j and r.random() < .5 else "") + r.choice(fim)
        rows.append((i + 1, pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(r.integers(365))), txt, t, int(np.clip(round(r.normal(4.5 if s[j] else 1.7, .6)), 1, 5)), "Positivo" if s[j] else "Negativo"))
    return pd.DataFrame(rows, columns=["comentario_id", "data", "comentario", "tema_real", "estrelas", "sentimento"])


def avaliacoes():
    r = _r(8)
    prods = {"Trilhos e montanha": ["Botas", "Mochila", "Tenda", "Bastões", "Lanterna", "Cantil"], "Corrida": ["Sapatilhas", "Relógio GPS", "Calções", "Meias técnicas", "Cinto hidratação", "Óculos desporto"], "Casa": ["Colchonete", "Halteres", "Elásticos", "Bicicleta estática", "Corda", "Kettlebell"]}
    it = [(p, k) for k, v in enumerate(prods.values()) for p in v]
    q = r.normal(0, .35, len(it))
    rows = []
    for u in range(1, 221):
        pref = r.dirichlet([.5, .5, .5])
        for j in r.choice(len(it), r.integers(5, 12), replace=False):
            rows.append((f"U{u:03d}", it[j][0], int(np.clip(round(2.2 + 2.8 * pref[it[j][1]] + q[j] + r.normal(0, .5)), 1, 5))))
    return pd.DataFrame(rows, columns=["utilizador", "produto", "avaliacao"])


def colaboradores():
    r, n = _r(9), 600
    dep = r.choice(["Operações", "Contact center", "TI", "Comercial"], n, p=[.3, .35, .15, .2])
    sat = r.normal(3.4, .8, n).clip(1, 5).round(1)
    form = r.poisson(18, n)
    tele = r.choice(["Sim", "Não"], n, p=[.45, .55])
    lam = np.exp(-4.1 + .55 * (dep == "Contact center") + .25 * (dep == "Comercial") - .42 * (sat - 3.4) - .018 * (form - 18) - .35 * (tele == "Sim"))
    t = r.weibull(1.25, n) / lam
    c = r.uniform(6, 84, n)
    return pd.DataFrame({"colaborador_id": np.arange(1, n + 1), "meses": np.minimum(t, c).clip(.5).round(1), "saiu": (t <= c).astype(int), "departamento": dep, "satisfacao": sat, "horas_formacao": form, "teletrabalho": tele, "idade": r.normal(38, 10, n).clip(19, 66).round()})


def rede():
    r = _r(10)
    eq = {"Operações": 14, "TI": 11, "Comercial": 12, "Financeira": 9}
    nos, g = [], []
    nomes = ["Ana", "Rui", "Sara", "João", "Marta", "Pedro", "Inês", "Tiago", "Rita", "Nuno", "Carla", "Luís", "Sofia", "Hugo", "Eva", "Paulo", "Joana", "Miguel", "Vera", "Bruno", "Lara", "Ivo", "Clara", "André", "Dora", "Filipe", "Elsa", "Gil", "Helena", "Jaime", "Leonor", "Mário", "Nádia", "Óscar", "Patrícia", "Raul", "Susana", "Tomás", "Úrsula", "Vasco", "Xavier", "Zita", "Alda", "Beatriz", "Caio", "Diana"]
    for e, k in eq.items():
        for _ in range(k):
            nos.append(nomes[len(nos)])
            g.append(e)
    rows = []
    for i in range(len(nos)):
        for j in range(i + 1, len(nos)):
            p = .38 if g[i] == g[j] else .018
            if i in (0, 14) and g[i] != g[j]:
                p = .16
            if r.random() < p:
                rows.append((nos[i], nos[j], int(1 + r.poisson(6 if g[i] == g[j] else 2))))
    return pd.DataFrame(rows, columns=["origem", "destino", "mensagens"])


def campanha():
    r, n = _r(11), 2400
    idade, gasto = r.normal(44, 13, n).clip(18, 85).round(), r.gamma(3, 60, n).round(2)
    freq = r.poisson(3 + gasto / 120)
    seg = r.choice(["Particular", "Família", "Sénior"], n, p=[.45, .35, .2])
    p = 1 / (1 + np.exp(-(-1.1 + .006 * (gasto - 180) + .22 * (freq - 4) - .012 * (idade - 44))))
    t = r.random(n) < p
    y0 = 40 + .35 * gasto + 6.5 * freq - .25 * (idade - 44) + r.normal(0, 28, n)
    y = (y0 + t * 18).clip(0).round(2)
    conv = r.random(n) < 1 / (1 + np.exp(-(-2.4 + .012 * (y - 120) + .25 * t)))
    return pd.DataFrame({"cliente_id": np.arange(1, n + 1), "recebeu_campanha": t.astype(int), "idade": idade, "gasto_anterior": gasto, "frequencia_compra": freq, "segmento": seg, "gasto_posterior": y, "converteu": conv.astype(int)})


def did():
    r = _r(12)
    rows = []
    for i in range(1, 121):
        tr_ = i <= 60
        b = r.normal(52 if tr_ else 47, 5)
        for m in range(1, 13):
            rows.append((f"Loja {i:03d}", "Com formação" if tr_ else "Sem formação", m, int(m > 6), round(b + .6 * m + (4.5 if tr_ and m > 6 else 0) + r.normal(0, 2.5), 1)))
    return pd.DataFrame(rows, columns=["loja", "grupo", "mes", "depois", "satisfacao"])


def _sk(fn):
    def f():
        from sklearn import datasets as D
        b = getattr(D, fn)(as_frame=True)
        d = b.frame.rename(columns=lambda c: c.replace(" (cm)", "").replace(" ", "_"))
        if fn != "load_diabetes":
            d["target"] = [str(b.target_names[i]) for i in d["target"]]
        return d.rename(columns={"target": {"load_iris": "especie", "load_wine": "produtor", "load_breast_cancer": "diagnostico", "load_diabetes": "progressao"}[fn]})
    return f


_S = ("Dados sintéticos", "Synthetic data")
_R = ("Dados reais (scikit-learn / UCI)", "Real data (scikit-learn / UCI)")
# chave: (função, título PT, título EN, setor PT, EN, origem, famílias, descrição PT, EN, legendas)
DEMOS = {
    "churn": (churn, "Cancelamento de clientes", "Customer churn", "Seguros", "Insurance", _S, ["classificacao", "explicar", "testes", "regressao_inf"], "1200 clientes de uma seguradora; objetivo: prever quem cancela.", "1,200 insurance customers; goal: predict who leaves.",
              {"antiguidade_meses": "Meses como cliente", "contrato": "Duração do contrato", "canal": "Canal de venda", "n_produtos": "Número de apólices", "premio_mensal": "Prémio mensal (€)", "reclamacoes_12m": "Reclamações nos últimos 12 meses", "app_digital": "Usa a aplicação móvel", "cancelou": "Cancelou no trimestre seguinte (variável-alvo)", "idade": "Idade (anos)", "cliente_id": "Identificador"}),
    "casas": (casas, "Preço de habitação", "House prices", "Imobiliário", "Real estate", _S, ["regressao", "linear", "influencia", "regressao_inf", "explicar"], "900 apartamentos; objetivo: estimar o preço de venda.", "900 flats; goal: estimate the sale price.",
              {"zona": "Zona da cidade", "area_m2": "Área útil (m²)", "quartos": "Número de quartos", "idade_anos": "Idade do edifício (anos)", "dist_metro_km": "Distância ao metro (km)", "elevador": "Tem elevador", "classe_energetica": "Classe energética (A a F)", "preco_eur": "Preço de venda (€) (variável-alvo)"}),
    "segmentos": (segmentos, "Segmentação de clientes", "Customer segmentation", "Retalho", "Retail", _S, ["clusters", "dimensao"], "840 clientes sem rótulos; objetivo: descobrir segmentos.", "840 unlabelled customers; goal: discover segments.",
                  {"idade": "Idade (anos)", "gasto_anual": "Gasto anual (€)", "visitas_ano": "Visitas por ano", "pct_online": "% de compras online", "itens_por_compra": "Itens por compra", "regiao": "Região"}),
    "cesto": (cesto, "Cesto de compras", "Market basket", "Retalho alimentar", "Grocery", _S, ["associacao", "rfm"], "2200 faturas com cliente, data e produto; regras de associação, sequências, RFM e coortes.", "2,200 invoices with customer, date and product; association rules, sequences, RFM and cohorts.",
              {"fatura": "Número da fatura (transação)", "cliente": "Cliente", "data": "Data da compra", "produto": "Produto comprado", "quantidade": "Unidades", "preco_unit": "Preço unitário (€)", "valor": "Valor da linha (€)"}),
    "vendas": (vendas, "Chamadas mensais", "Monthly calls", "Contact center", "Contact centre", _S, ["series"], "9 anos de chamadas mensais com tendência, sazonalidade e uma quebra.", "9 years of monthly calls with trend, seasonality and one disruption.",
               {"mes": "Mês", "chamadas": "Chamadas recebidas", "campanha": "Houve campanha (1 = sim)"}),
    "fraude": (fraude, "Fraude em sinistros", "Claims fraud", "Seguros", "Insurance", _S, ["anomalias", "classificacao"], "2500 sinistros com cerca de 3,5% de fraude: classes desequilibradas e anomalias.", "2,500 claims, about 3.5% fraud: imbalanced classes and anomalies.",
               {"valor_reclamado": "Valor reclamado (€)", "dias_desde_apolice": "Dias entre o início da apólice e o sinistro", "sinistros_anteriores": "Sinistros anteriores", "hora_ocorrencia": "Hora (0-23)", "tipo": "Ramo", "testemunhas": "Houve testemunhas (1 = sim)", "fraude": "Fraude confirmada (variável-alvo)"}),
    "comentarios": (comentarios, "Comentários de clientes", "Customer comments", "Serviços", "Services", _S, ["texto"], "360 comentários em português; temas, sentimento e classificação de texto.", "360 comments in Portuguese; topics, sentiment and text classification.",
                    {"comentario": "Texto do comentário", "tema_real": "Tema com que o texto foi gerado", "estrelas": "Avaliação de 1 a 5", "sentimento": "Sentimento com que o texto foi gerado"}),
    "avaliacoes": (avaliacoes, "Avaliações de produtos", "Product ratings", "Comércio eletrónico", "E-commerce", _S, ["recomendacao"], "220 utilizadores e 18 produtos; sistemas de recomendação.", "220 users and 18 products; recommender systems.", {"utilizador": "Utilizador", "produto": "Produto", "avaliacao": "Avaliação de 1 a 5"}),
    "colaboradores": (colaboradores, "Retenção de colaboradores", "Employee retention", "Recursos humanos", "Human resources", _S, ["sobrevivencia"], "600 colaboradores; tempo até à saída, com censura.", "600 employees; time until leaving, with censoring.",
                      {"meses": "Meses de observação", "saiu": "1 = saiu; 0 = ainda na empresa (censurado)", "departamento": "Departamento", "satisfacao": "Satisfação (1 a 5)", "horas_formacao": "Horas de formação por ano", "teletrabalho": "Tem teletrabalho"}),
    "rede": (rede, "Rede de colaboração", "Collaboration network", "Organizações", "Organisations", _S, ["redes"], "Mensagens entre 46 pessoas de quatro equipas.", "Messages between 46 people in four teams.", {"origem": "Pessoa A", "destino": "Pessoa B", "mensagens": "Mensagens trocadas (peso)"}),
    "campanha": (campanha, "Efeito de uma campanha", "Campaign effect", "Marketing", "Marketing", _S, ["causal", "testes"], "2400 clientes; a campanha foi dirigida a quem já comprava mais. Efeito verdadeiro simulado: +18 €.", "2,400 customers; the campaign targeted better buyers. Simulated true effect: +€18.",
                 {"recebeu_campanha": "Tratamento (1 = recebeu)", "gasto_anterior": "Gasto antes da campanha (€)", "frequencia_compra": "Compras no período anterior", "gasto_posterior": "Gasto depois da campanha (€)", "converteu": "Comprou o produto promovido (1 = sim)"}),
    "did": (did, "Formação em lojas (antes/depois)", "Store training (before/after)", "Retalho", "Retail", _S, ["causal"], "120 lojas, 12 meses; metade recebeu formação no mês 7. Efeito verdadeiro simulado: +4,5 pontos.", "120 stores, 12 months; half were trained in month 7. Simulated true effect: +4.5 points.", {"grupo": "Grupo", "mes": "Mês (1-12)", "depois": "1 = após a formação", "satisfacao": "Satisfação do cliente (0-100)"}),
    "iris": (_sk("load_iris"), "Íris de Fisher", "Fisher's iris", "Botânica", "Botany", _R, ["classificacao", "clusters", "dimensao"], "150 flores, 3 espécies.", "150 flowers, 3 species.", {"especie": "Espécie (variável-alvo)"}),
    "vinho": (_sk("load_wine"), "Vinhos italianos", "Italian wines", "Agroalimentar", "Food", _R, ["classificacao", "dimensao", "clusters", "influencia"], "178 vinhos, 13 análises químicas, 3 produtores.", "178 wines, 13 chemical measures, 3 producers.", {"produtor": "Produtor (variável-alvo)"}),
    "cancro": (_sk("load_breast_cancer"), "Diagnóstico da mama (Wisconsin)", "Breast diagnosis (Wisconsin)", "Saúde", "Health", _R, ["classificacao", "dimensao", "selecao"], "569 biópsias, 30 medidas. Só para fins pedagógicos.", "569 biopsies, 30 measures. For teaching only.", {"diagnostico": "malignant = maligno; benign = benigno"}),
    "diabetes": (_sk("load_diabetes"), "Progressão da diabetes", "Diabetes progression", "Saúde", "Health", _R, ["regressao", "linear", "influencia", "regressao_inf", "selecao"], "442 doentes, 10 variáveis já padronizadas.", "442 patients, 10 standardised variables.", {"progressao": "Progressão da doença após um ano (variável-alvo)", "bmi": "Índice de massa corporal", "bp": "Tensão arterial média"}),
}


def load(key: str):
    return DEMOS[key][0]()
