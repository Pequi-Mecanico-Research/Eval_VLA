# Métricas

Cada classe de métricas herda de `EvalVLA` e cada método decorado com `@metric` é uma métrica.

Estrutura usada para cada método:

- **Para que serve:**
- **O que faz:**
- **Variáveis de entrada:**
- **Retorno:**

---

## Statistical

`statistical.py` — Relatório estatístico: taxa de sucesso, tempo de conclusão da tarefa (média e desvio padrão, em segundos) e latência de inferência no hardware em uso (média e p95).

### `success_rate`

- **Para que serve:** Verificar se a política moveu os objetos da mesa para o recipiente.
- **O que faz:** Conta os objetos nas ROIs antes e depois da ação da política e compara. O único modo disponível (`task_mode`) é:
  - `"model_segmentation"`: conta os objetos de `prompt` dentro das ROIs usando `model`, em `before_task_image` e `after_task_image`. Precisa de `prompt` e `rois`.
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `task_name` | Tarefa avaliada (atualmente apenas `"Organize_the_table"`). Aceita variações de maiúsculas, separadores (espaço, `_`, `-`, CamelCase), artigos e pequenos erros de digitação (ex.: `"organise the table"`). Nomes desconhecidos geram um aviso e contam como falha. |
  | `task_mode` | Apenas `"model_segmentation"`; outros valores geram `ValueError`. |
  | `before_task_image` | Imagem da mesa logo antes de a política agir. |
  | `after_task_image` | Imagem da mesa logo depois de a política agir. |
  | `prompt` | Nomes/descrições dos objetos a segmentar (padrão: `["Toy Cube"]`). |
  | `rois` | Regiões de interesse onde os objetos começam (mesa) e terminam (recipiente). |
  | `model_name` | Modelo de detecção usado no modo `"model_segmentation"`: `"sam3"`, `"yoloworld"` (mais leve e rápido), ou `"yoloe"` (o YOLOE não aceita prompts com espaço). |
  | `model_weights` | Caminho do arquivo de pesos (ex.: `sam3.pt`) de `model_name`, usado em `"model_segmentation"`. Se `None`, procura em `model_weights/<model_name>.pt` dentro do pacote, que não vem no `pip install`; baixe em https://huggingface.co/facebook/sam3 (ver README da raiz). Só é lido na primeira vez que o detector é criado. Com `"yoloworld"`, o peso é baixado automaticamente nesse caminho se não existir (o nome deve ser oficial, ex.: `yolov8s-world.pt`). |
  | `image_dim` | Tamanho (quadrado) da inferência. Se `None`, usa 640 no `"sam2"` e no `"yoloworld"` e 644 no `"sam3"` (múltiplos do stride). Só é lido na primeira vez que o detector é criado. |
  | `conf` | Confiança mínima de uma detecção. Padrão 0.5; `None` usa o padrão do modelo (0.25 nos modelos SAM e no `"yoloe"`, 0.5 no `"yoloworld"`). Só é lido na primeira vez que o detector é criado. |

- **Retorno:** dict com `successes` (bool), `objects_on_table_before` e `objects_in_container_after` (int, ou `None` para tarefas desconhecidas).

### `task_completion_time`

- **Para que serve:** Medir quanto tempo a política levou para concluir o episódio.
- **O que faz:** Acumula as durações dos episódios e calcula média, mediana e desvio padrão. Chamar uma vez por episódio, depois que a política para de agir.
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `start_time` | Início do episódio, de `time.perf_counter()`, em segundos. |
  | `end_time` | Fim do episódio, de `time.perf_counter()`, em segundos. |
  | `format` | Unidade das durações retornadas: `"sec"`, `"min"` (padrão) ou `"hour"`. Usar a mesma em todos os episódios. |
  | `precision` | Casas decimais usadas para arredondar os valores retornados. |

- **Retorno:** dict com `task_completion_list` (duração deste episódio), `task_completion_mean`, `_median` e `_std` sobre todos os episódios até agora, e `task_completion_unit` (o `format` usado).

### `inference_latency`

- **Para que serve:** Medir o tempo de inferência da política em cada passo.
- **O que faz:** Acumula as latências ao longo do episódio e calcula média, mediana, desvio padrão e p95. Chamar uma vez por passo, envolvendo apenas a chamada da política.
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `inference_time_start` | Tempo logo antes da chamada da política, de `time.perf_counter()`, em segundos. |
  | `inference_time_end` | Tempo logo depois da chamada da política, de `time.perf_counter()`, em segundos. |
  | `steps_per_episode` | Número de passos da política em um episódio, usado para reiniciar as latências acumuladas no próximo episódio. |
  | `precision` | Casas decimais usadas para arredondar os valores retornados. |

- **Retorno:** dict com `inference_latency_sec_list` (latência deste passo) e `inference_latency_sec_mean`, `_median`, `_std` e `_p95` das latências acumuladas, em segundos.

---

## Operation

`operation.py` — Métricas operacionais: taxa de intervenção humana, detecção de colisão, detecção de jerks (movimentos bruscos) e taxa de falha de reset.

### `human_intervention_rate`

- **Para que serve:** Detectar se um humano entrou na cena durante o episódio, ou seja, precisou intervir manualmente.
- **O que faz:** Segmenta o vídeo do episódio procurando o que está em `prompt` e retorna os intervalos de tempo com presença humana. Chamar uma vez por episódio, sobre o vídeo gravado.
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `video_path` | Vídeo do episódio. |
  | `model_name` | Modelo de detecção usado para encontrar o humano no vídeo (padrão `"yoloworld"`): `"sam2"`, `"sam3"`, `"yoloworld"` (mais leve e rápido) ou `"yoloe"` (não aceita prompts com espaço). |
  | `prompt` | Descrições do que conta como intervenção humana (padrão: `["hand", "human_arm"]`, sem espaço para também funcionar no `"yoloe"`). |
  | `precision` | Casas decimais usadas para arredondar os valores retornados. |
  | `model_weights` | Caminho do arquivo de pesos (ex.: `sam3.pt`) de `model_name`. Se `None`, procura em `model_weights/<model_name>.pt` dentro do pacote, que não vem no `pip install`; baixe em https://huggingface.co/facebook/sam3 (ver README da raiz). Só é lido na primeira vez que o detector é criado. Com `"yoloworld"`, o peso é baixado automaticamente nesse caminho se não existir (o nome deve ser oficial, ex.: `yolov8s-world.pt`). |
  | `image_dim` | Tamanho (quadrado) da inferência. Se `None`, usa 640 no `"sam2"` e no `"yoloworld"` e 644 no `"sam3"` (múltiplos do stride). Só é lido na primeira vez que o detector é criado. |
  | `conf` | Confiança mínima de uma detecção. Padrão 0.1 (baixo, para achar mãos parcialmente visíveis); `None` usa o padrão do modelo (0.70 nos SAM, 0.5 no `"yoloworld"`). Só é lido na primeira vez que o detector é criado. |
  | `**detection_kwargs` | Argumentos extras repassados para `ObjectDetection.run`. |

- **Retorno:** dict com `human_interventions` (número de intervalos com humano), `human_intervention_sec` (tempo total com humano), `human_intervention_intervals` (lista de (início, fim) em segundos) e `human_intervention_rate` (fração dos `episodes` com ao menos uma intervenção até agora).

### `collision_rate`

- **Para que serve:** Detectar contato não intencional (colisão) durante o episódio a partir dos torques das juntas.
- **O que faz:** Chamar a cada passo de controle. No modo `"gmo"`, um observador de momento generalizado estima o torque externo com o modelo dinâmico (URDF, com o efetuador e o atrito configurados no driver) e as posições, velocidades, acelerações e esforços medidos; no modo `"driver"`, usa os esforços externos informados pelo driver. A colisão é validada quando o sinal de uma mesma junta fica acima do limite por `min_samples` chamadas consecutivas. Os primeiros 0,5 s de cada episódio e timestamps repetidos são ignorados.
- **Calibração (recomendada):** rode um episódio representativo **sem contato** e chame `operation.save_collision_calibration("calibration/collision_gmo.json")` antes de `end_episode()`; depois passe o arquivo em `calibration`. No exemplo: `uv run -m examples.operation_eval --calibrate_collision`. Para conferir o modelo com o braço parado: `uv run -m examples.collision_model_check`.
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `driver` | Driver do braço Trossen conectado, lido a cada chamada. O efetuador configurado nele precisa ser o físico. |
  | `mode` | `"gmo"` ou `"driver"`. |
  | `thresholds` | Valor absoluto máximo aceito por junta do braço, em Nm, quando não há `calibration`. |
  | `gain` | Ganho K_O do observador no modo `"gmo"`, em 1/s. Valores maiores reagem mais rápido, mas adicionam ruído. |
  | `precision` | Casas decimais usadas para arredondar os valores retornados. |
  | `calibration` | JSON da calibração: subtrai a média de cada junta e usa o limite `max(k·σ, 0,5 Nm)`. Lido na primeira chamada de cada episódio. |
  | `k` | Número de desvios-padrão do limite calibrado (padrão 5). |
  | `min_samples` | Amostras consecutivas acima do limite que validam a colisão (padrão 5). |

- **Retorno:** dict com `collision_mode`, `collision_detected` (neste episódio), `collision_values` (sinal atual por junta, sem a média), `collision_thresholds`, `collision_streaks` (maior sequência acima do limite por junta), `collision_min_samples` `collision_peaks` (maior valor absoluto por junta no episódio) e `collision_episode` (lista dos steps do episódio em que alguma junta passou do limite; um step é cada chamada da função, começando em 0). Levanta `ValueError` para modo inválido ou calibração de outro modo, e `FileNotFoundError` se o arquivo não existir.

### `jerks_rate`

- **Para que serve:** Detectar movimento brusco (mudança abrupta de aceleração) das juntas durante o episódio.
- **O que faz:** Chamar a cada passo de controle. O driver da Trossen sempre devolve aceleração zero, então o jerk é a **segunda derivada da velocidade**: as velocidades das juntas passam por uma mediana móvel (remove picos de 1 amostra) e uma média móvel (reduz ruído), e o jerk é a diferença de duas acelerações consecutivas (diferenças finitas da velocidade filtrada) dividida pelo tempo entre elas. Cada vez que o `|jerk|` de uma junta passa do limite conta 1 ocorrência (precisa voltar para baixo para contar de novo). O episódio é marcado quando uma mesma junta atinge `min_occurrences`. As janelas são em amostras: as primeiras `median_window + smoothing_window` chamadas do episódio retornam jerk zero (duas derivadas precisam de 3 amostras filtradas). Chamadas com timestamp repetido são ignoradas pelo filtro, mas contam como step. Um step é cada chamada da função no episódio (começando em 0).
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `driver` | Driver do braço Trossen conectado, lido a cada chamada. |
  | `joint_jerk_thresholds` | Jerk máximo aceito por junta, em rad/s³ (m/s³ para a garra). Calculado pela 2ª derivada da velocidade filtrada: calibre no robô. |
  | `min_occurrences` | Ocorrências de uma mesma junta para marcar o episódio (padrão 3). |
  | `median_window` | Amostras da mediana móvel (padrão 3). Lido na primeira chamada de cada episódio. |
  | `smoothing_window` | Amostras da média móvel (padrão 5). Lido na primeira chamada de cada episódio. |
  | `precision` | Casas decimais usadas para arredondar os valores retornados. |

- **Retorno:** dict com `jerks_detected` (neste episódio), `jerks_values` (jerk atual por junta, com sinal), `jerks_thresholds`, `jerks_exceedances` (ocorrências por junta no episódio), `jerks_min_occurrences`, `jerks_peaks` (maior `|jerk|` por junta no episódio) e `jerks_episode` (lista dos steps do episódio em que alguma junta passou do limite). No CSV, `jerks_values` é o do último passo do episódio. Como mudou de aceleração para velocidade, os limites de `joint_jerk_thresholds` precisam ser recalibrados.

### `reset_failure_rate`

- **Para que serve:** Verificar se o braço voltou à pose de reset (sleep), ou seja, se o procedimento de reset funcionou.
- **O que faz:** Compara as posições atuais das juntas com a pose de reset e marca falha se algum erro passar da tolerância. Chamar uma vez por episódio, quando o braço deveria estar na pose de reset.
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `driver` | Driver do braço Trossen conectado, lido na chamada. |
  | `sleep_positions` | Posições esperadas das juntas na pose de reset, nas unidades do driver. |
  | `tolerance` | Erro absoluto máximo aceito por junta; acima dele o reset conta como falho. |
  | `precision` | Casas decimais usadas para arredondar os valores retornados. |

- **Retorno:** dict com `reset_failed` (neste episódio), `reset_max_joint_error`, `reset_joint_errors` (por junta), `reset_tolerance` e `reset_failure_rate` (fração dos episódios com reset falho até agora).

---

## LongHorizon

`long_horizon.py` — Tarefas de longo horizonte: taxa de conclusão de subtarefas, comprimento médio da sequência concluída e distribuição das posições de falha ao longo da sequência. **Os três métodos ainda não estão implementados.**

### `subtask_completion_rate`

- **Para que serve:** Medir a fração das subtarefas individuais concluídas, independente de a sequência completa ter tido sucesso.
- **O que faz:** Chamar uma vez por episódio. *(Não implementado ainda.)*
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `subtasks_completed` | Um bool por subtarefa, em ordem de execução; `True` se aquela subtarefa foi concluída. |

- **Retorno:** dict com a taxa de conclusão de subtarefas. *(Não implementado ainda.)*

### `average_completed_sequence_length`

- **Para que serve:** Medir o número médio de subtarefas consecutivas concluídas desde o início da sequência (no estilo CALVIN).
- **O que faz:** Chamar uma vez por episódio. *(Não implementado ainda.)*
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `subtasks_completed` | Um bool por subtarefa, em ordem de execução; `True` se aquela subtarefa foi concluída. |

- **Retorno:** dict com o comprimento médio da sequência concluída. *(Não implementado ainda.)*

### `failure_position_distribution`

- **Para que serve:** Mostrar em qual ponto da sequência as falhas se concentram.
- **O que faz:** Histograma do índice da subtarefa (começando em 1) em que cada tentativa falhou pela primeira vez. Chamar uma vez por episódio. *(Não implementado ainda.)*
- **Variáveis de entrada:**

  | Variável | Descrição |
  |---|---|
  | `subtasks_completed` | Um bool por subtarefa, em ordem de execução; `True` se aquela subtarefa foi concluída. |

- **Retorno:** dict com a distribuição das posições de falha. *(Não implementado ainda.)*

---

## Drift

`drift.py` — Dados de produção vs. treino: contrato de entrada (camada 0) e deriva das distribuições de estado e ação (camada 1). Construtor: `Drift(config, reference_path, output_dir="eval_results", run_dir=None, name=None)`, onde `reference_path` é o `.npz` gerado por `build_reference(dataset_lerobot_v21, reference.npz)` (ou pela CLI `build`). O detalhe por dimensão fica em `self.state_detail` / `self.action_detail` / `self.contract_issues` e em `<name>_drift_detail.json` no `output_dir`.

Todos os métodos recebem o mesmo `episode` (dict, por exemplo o `.npz` salvo pelo cliente) e devem ser chamados uma vez por episódio.

| Chave de `episode` | Descrição |
|---|---|
| `state` | Estados, shape `(T, dim_estado)`. |
| `actions` | Ações previstas, shape `(..., dim_acao)`; os eixos iniciais são achatados. |
| `prompt` | Instrução enviada ao modelo. |
| `cam_high`, `cam_wrist`, `cam_low` | Imagens `(N, 3, 224, 224)` `uint8`, com letterbox. |

### `contract`

- **Para que serve:** Detectar entradas fora do contrato do treino antes de olhar as distribuições.
- **O que faz:** Verifica a dimensão do estado, se o prompt está entre os do treino, formato e dtype das imagens, presença do letterbox (faixas de 28 linhas com média ≤ 5) e ordem RGB/BGR (média por canal comparada à do treino; heurística pouco confiável em cenas cinzas).
- **Variáveis de entrada:** `episode` (`state`, `prompt` e as câmeras).
- **Retorno:** dict com `contract_ok` (bool) e `contract_issues` (problemas separados por `"; "`, `""` se ok).

### `state_drift`

- **Para que serve:** Medir o quanto os estados em produção se afastam dos vistos no treino.
- **O que faz:** Por dimensão, calcula a fração dos valores fora de [q01, q99] do treino e a distância de Wasserstein (média da diferença entre 101 quantis) dividida pelo desvio padrão do treino.
- **Variáveis de entrada:** `episode["state"]`.
- **Retorno:** dict com `state_wasserstein_std_max`, `state_wasserstein_std_mean`, `state_frac_outside_max` e `state_worst_dim` (dimensão com maior Wasserstein).

### `action_drift`

- **Para que serve:** Medir o quanto as ações previstas se afastam das ações do treino.
- **O que faz:** Mesma conta de `state_drift`, aplicada a `episode["actions"]` achatado contra as ações do treino.
- **Variáveis de entrada:** `episode["actions"]`.
- **Retorno:** dict com `action_wasserstein_std_max`, `action_wasserstein_std_mean`, `action_frac_outside_max` e `action_worst_dim`.

Referência no dataset `widowxai-organize-the-table-effort-v21`: o máximo por episódio de `wasserstein_std` nos 50 episódios de treino tem p50 = 0.65, p95 = 0.98 e máx = 1.49 (estado e ação). Valores acima disso num episódio de produção indicam drift maior que a variação entre episódios de treino.

---

## FailureAnalysis

`failure_analysis.py` — Análise de falhas. Classifica o episódio em tipos de falha: percepção, compreensão de linguagem, planejamento, preensão (grasp), controle, recuperação e hardware/calibração.

### `vlm_failure_type`

- **Para que serve:** Descobrir, com um modelo visão-linguagem (VLM, via Ollama ou Hugging Face), qual tipo de falha o vídeo do episódio mostra.
- **O que faz:** Amostra `vlm_frames` frames dos últimos `window_s` segundos do vídeo e os envia ao VLM junto com o nome da tarefa e o critério de sucesso do config. Roda automaticamente quando `FailureAnalysis` é criada.
- **Variáveis de entrada:** O método não recebe argumentos; as entradas são definidas no `__init__`.

  | Variável (`__init__`) | Descrição |
  |---|---|
  | `video_path` | Vídeo do episódio analisado. |
  | `window_s` | Janela final do vídeo (em segundos) usada na análise. |
  | `vlm_model` | Modelo usado. Padrão: `qwen3.5:latest` no modo `"ollama"` e `Qwen/Qwen3.5-9B` no modo `"hf"`. |
  | `mode` | `"ollama"` (padrão) ou `"hf"` (inferência local com `transformers`; instale com `pip install "eval_vla[hf]"`). `vlm_host`, `vlm_timeout_s` e `vlm_num_ctx` só valem no `"ollama"`. |
  | `model_weights` | Só no `"hf"`: pasta dos pesos (uma por modelo), baixados nela se ainda não existirem (cerca de 19 GB no 9B). Se `None`, usa `model_weights/<nome do modelo>` dentro do pacote. |
  | `vlm_host` | Endereço do servidor Ollama. |
  | `vlm_frames` | Número de frames amostrados para o VLM. |
  | `debug_video` | Salva um vídeo com os frames enviados ao VLM. |
  | `vlm_timeout_s` | Tempo limite da requisição ao VLM, em segundos. |
  | `vlm_num_ctx` | Tamanho do contexto (`num_ctx`) do VLM. |

- **Retorno:** dict com `vlm_failure_type` (nome de um `FailureType`, ou `None` se a resposta não foi reconhecida), `vlm_model` e `vlm_raw_reply` (resposta do modelo em texto).
