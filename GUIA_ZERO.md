# Zero · Como as etapas se conectam

**Ponto de retomada** — Etapa 4, *Submit the Member top picks page*. As três anteriores constam como concluídas no Zero Desktop. O indicador de 90% mede o avanço na atividade guiada. O aceite da página ainda depende da entrega. As etapas 5 e 6 são a preparação dos slides e a apresentação para Verity.

## Por que existem dois cortes?

Considere um membro com três títulos no histórico até 22 de setembro e uma primeira visualização de um quarto título em 27 de setembro.

| Pergunta | O que o sistema sabe | O que fazer com o quarto título |
|---|---|---|
| Dado o passado desse membro, o modelo antecipa seu último título novo? | Três títulos | Escondê-lo e marcar um acerto se aparecer entre os dez |
| Em 9 de novembro, quais títulos esse membro ainda pode descobrir? | Quatro títulos | Bloqueá-lo porque já tinha sido assistido em setembro |

As respostas parecem contraditórias quando a data de referência fica implícita. A primeira pergunta mede a capacidade de prever uma escolha individual. A segunda fixa uma data para todos e define a lista de títulos permitidos na demonstração. Um mesmo filme pode ser a resposta correta no primeiro exercício e uma recomendação proibida no segundo.

**Decisão de engenharia** — manter os dois protocolos com nomes, arquivos e resultados separados. O exercício com corte por membro continua reproduzível. A planilha *Pass Rules* da etapa 4 exige bloquear o histórico de 17 de agosto a 9 de novembro, inclusive. Retreinar com esse mesmo corte foi uma decisão nossa para evitar informação posterior. A planilha não prescreve a arquitetura nem todos os detalhes de treino.

## Roteiro para localizar os arquivos

| Etapa | Entrada e decisão | Onde conferir |
|---|---|---|
| 1 · Limpeza | Descartar duração ausente ou acima do tempo de catálogo para treino. Preservar a informação de que houve registro para exclusão operacional. | [clean_data.py](clean_data.py) e [build_snapshot.py](build_snapshot.py) |
| 2 · Treino histórico | Último título novo por membro, com repetições posteriores fora do treino. Datas de corte diferentes permitem que outros perfis tenham eventos posteriores. | [data/clean](data/clean), [train_two_tower.py](train_two_tower.py) e [two_tower.py](two_tower.py) |
| 3 · API | Um perfil por membro, vetores no Qdrant, busca exata e reordenação. | [ranking.py](ranking.py), [recommendation_store.py](recommendation_store.py) e [api.py](api.py) |
| 4 · Revisão | Consulta HTTP nova, dez linhas, tempo de resposta e teste de 24 consultas. | [picks_client.py](picks_client.py), [streamlit_app.py](streamlit_app.py) e [review_live.py](review_live.py) |
| 5 e 6 · Comunicação | Explicar escolhas, evidências e limites. Os enunciados completos ainda não estavam visíveis. | Resultados e limitações abaixo |

A versão de referência anterior é o commit [cff1857](https://github.com/GabrielSOliveir/netflix-data-cleaning/tree/cff18575a338d498944239b1a06b137602951dd7). O diretório público `serving/` e os exemplos em `saved_responses/` são registros da etapa 3. Os pesos da API atual ficam em `private/serving/` no computador, separados do histórico e da demonstração sintética em `demo/serving/`.

## O que mudou na recomendação

O Two-Tower original pontua um par com o produto escalar entre o membro e o vetor do título, que inclui uma parcela própria aprendida por ID. Soma ainda um viés por título inicialmente ligado à popularidade. A primeira API removeu essas duas parcelas, concatenou texto e passou a usar cosseno. Ela preservou pesos, mas mudou o cálculo. Os testes de formato da resposta não detectavam essa perda de qualidade.

No mesmo teste histórico de 585 pessoas, a reprodução offline dos arquivos antigos mostrou o seguinte.

| Cálculo com os mesmos dados | Acertos | Hit@10 |
|---|---:|---:|
| Original, 64 dimensões | 353 | 60,34% |
| Sem o vetor individual | 297 | 50,77% |
| Sem o viés | 309 | 52,82% |
| Sem os dois | 198 | 33,85% |
| Sem os dois, com cosseno | 208 | 35,56% |
| Versão anterior da API, com texto e cosseno | 201 | 34,36% |

Agora o Qdrant usa produto escalar entre `[usuário, 1]` e `[torre do título + vetor individual, viés]`. A coordenada extra preserva o viés. Na exportação o cálculo é comparado à função original. O erro absoluto máximo observado foi inferior a 0,000001. A busca lê 300 candidatos, um custo aceitável aqui. Um catálogo de milhões de títulos exigiria outra estratégia de recuperação.

### Política de descoberta

1. Excluir os títulos com qualquer evento bruto no período. Assim, inclusive eventos com duração duvidosa bloqueiam uma recomendação repetida. Essa interpretação conservadora segue a evidência pedida na planilha.
2. Transformar o score aprendido em posição percentílica entre os elegíveis. Para títulos com pelo menos cinco visualizações válidas, a ordem relativa aprendida é preservada antes da política de descoberta.
3. Para menos de cinco visualizações, combinar esse percentil com conteúdo. O peso aprendido é o número de visualizações dividido por cinco, limitado a um. O conteúdo usa 80% de participação do gênero principal no histórico bruto e 20% de similaridade textual positiva com o perfil. Eventos fora do catálogo entram no denominador e não votam em nenhum gênero.
4. Entre lançamentos marcados como série nova, sem visualizações válidas e cujo gênero supera **50%** dos eventos do membro, o mais compatível recebe uma vaga se necessário. Para manter ordem decrescente, seu score final passa ao menor valor representável acima do décimo quando ficaria de fora. Nenhum ID específico aparece nessa decisão.

O campo `score` representa a prioridade final, com a política aplicada. Ele não é probabilidade de clique. Os pesos e o limite de cinco são hipóteses explícitas. O critério de maioria e a vaga de descoberta implementam a leitura adotada da regra comercial. A cobertura é garantida pela política e não prova interesse futuro.

## Evidência do corte de 9 de novembro

O processamento encontrou 4.622 eventos brutos de 599 membros. Após a limpeza, 3.635 eventos de 597 membros alimentaram o treino. Os dois membros que perderam todo o histórico válido continuam com exclusões e perfil de entrada zerado. Quem não aparece no período recebe HTTP 404.

O catálogo da revisão de dezembro inclui 300 títulos. Para medir o passado, o lançamento de 20 de novembro foi excluído da função de perda, do ajuste do vocabulário, dos pesos de texto e dos candidatos históricos. A avaliação usa apenas os títulos já disponíveis em 9 de novembro. O treino reaproveita os hiperparâmetros da etapa 2, escolhidos em outro protocolo. Estes resultados são uma análise retrospectiva, sem garantia de independência de todas as decisões anteriores.

Na semana de 10 a 16 de novembro houve 378 registros brutos. Dos 233 membros com eventos válidos, 171 tinham pelo menos um título elegível novo. Para cada um usamos o primeiro desses títulos. Os outros 62 não forneciam uma resposta válida para essa pergunta.

| Teste com os mesmos 171 membros | Acertos | Hit@10 | NDCG@10 |
|---|---:|---:|---:|
| Populares ainda não assistidos | 32 | 18,71% | 0,11712 |
| Two-Tower retreinado | 112 | 65,50% | 0,32826 |
| Híbrido | 112 | 65,50% | 0,32833 |

O empate em acertos vale para a semana anterior ao lançamento. Não permite concluir que reservar uma vaga em dezembro tenha custo zero. A diferença de 60,34% para 65,50% tampouco mede um ganho do modelo, pois mudaram os membros, o treino e o alvo.

Na simulação de dezembro com o catálogo completo, a série passou de zero aparições no Top 10 aprendido para 47 nos 47 perfis com maioria do gênero. As 24 entradas de revisão correspondem a 23 pessoas, com uma repetição deliberada. As listas calculadas localmente ficaram sem repetição de ID e sem sobreposição com o histórico bruto. A latência real da lista deve ser medida por HTTP no ambiente da apresentação.

## Como conferir antes da entrega

No Mac preparado, abra `Iniciar.command` na raiz do projeto. Na primeira execução ele instala as dependências no ambiente local e precisa de acesso ao PyPI. O programa inicia API e Streamlit, executa as 24 chamadas se a lista estiver disponível e abre a página. Ctrl+C encerra os dois serviços. O [README](README.md) traz os comandos separados e a reprodução a partir dos arquivos de origem.

- Verifique dez IDs distintos, nomes e gêneros em todas as linhas. Compare com o histórico bruto até 9 de novembro.
- A lista oficial contém 24 posições. A repetição nas posições 5 e 19 conta duas vezes. Testes extras consecutivos nas posições 3 e 21 e recargas nas posições 8 e 13 ficam separados do P95 oficial.
- O temporizador envolve somente a chamada GET, inclusive a transferência. A leitura do JSON e a renderização ficam fora. P95 deve ser estritamente menor que 50 ms, calculado com interpolação linear. Cada tentativa usa um cliente novo.
- A página deve limpar os resultados anteriores quando receber um membro desconhecido. Confira erros de conexão e respostas incompletas.
- A execução pública usa históricos sintéticos. Cite o ambiente e a lista utilizada ao apresentar qualquer medição. O teste automatizado de HTTP não substitui uma observação manual das recargas na interface.
