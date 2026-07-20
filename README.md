# Inferência em Tempo Real (`Real_time/`)

Ponto de entrada para rodar o pipeline de detecção + leitura de placas sobre
um **stream de vídeo ao vivo** (câmera do celular ou IP camera) — em vez de
uma imagem única, lote ou vídeo já gravado.

> **Só precisa de imagem/lote/vídeo gravado?** Use `PL_placas_ocr/` direto —
> ver `PL_placas_ocr/GUIA_INFERENCIA.md`. Este diretório é só para câmera ao
> vivo (demo, apresentação, teste em campo).

## Relação com `PL_placas_ocr/`

Este diretório **não duplica** lógica de detecção/OCR — `inference.py`
insere a raiz de `PL_placas_ocr/` no início do `sys.path` e importa
`app.detector.PlateDetector`, `app.ocr.PlateOCR` e `app.pipeline.Pipeline`
de lá diretamente (mesmo modelo `models/best.pt`, mesma cascata de OCR,
mesma validação de formato BR). `Real_time/` só embrulha isso para
streaming + desenha caixa/texto no frame.

**Pré-requisito de layout:** `Real_time/` e `PL_placas_ocr/` precisam
continuar como irmãos, dentro da mesma pasta pai (`P3/`) — o caminho do
modelo e o import acima são relativos a essa estrutura (`../PL_placas_ocr`).

## Estrutura

```
Real_time/
├── README.md        # este arquivo
├── requirements.txt # dependências específicas de streaming
├── app.py           # ponto de entrada: escolhe o modo de execução (SOURCE)
├── inference.py      # classe Detector — embrulha o pipeline de PL_placas_ocr
├── index.html        # front-end da UI usada no modo "webrtc"
└── Real Time.zip      # backup do zip original enviado pelo usuário — não
                       # versionado (.gitignore raiz, *.zip), pode ser
                       # apagado sem perda (conteúdo já extraído acima)
```

`__pycache__/` é gerado automaticamente e já ignorado pelo `.gitignore` da
raiz do repositório.

## Os três modos de execução (`SOURCE` em `app.py`)

| Modo | Como funciona | Quando usar |
|---|---|---|
| `ipcam` (padrão) | `cv2.VideoCapture` puxa frames direto de um app de IP camera no celular (IP Webcam / IP Camera Lite), sem navegador, sem WebRTC. | Iteração rápida no pipeline em si — loop mais curto, sem dança de permissão de câmera/navegador. |
| `webrtc` | Sobe um FastAPI + FastRTC, serve `index.html` (UI própria, sem Gradio) e recebe o vídeo da câmera do navegador do celular via WebRTC. | Demo/apresentação — QR code, câmera frontal/traseira, slider de confiança ao vivo, acesso remoto via Tailscale. |
| `video` | Toca um arquivo de vídeo já gravado (`VIDEO_PATH`) frame a frame pelo mesmo laço "detecta e mostra" do modo `ipcam` — sem gerar `.mp4` anotado nem `.csv` (isso é o que `PL_placas_ocr/processar_video.py` faz). | Testar o comportamento **ao vivo** contra um clipe já existente (ex.: vídeo noturno de qualidade ruim), sem precisar de celular/câmera IP em mãos. |

Os três chamam a mesma função `detection()` → `Detector.detect_objects()` em
`inference.py`, então o comportamento de detecção/OCR é idêntico; só muda a
origem do frame e a apresentação.

### Modo `video` — testando contra clipes gravados

```bash
SOURCE=video python app.py                                  # usa o VIDEO_PATH padrão
SOURCE=video VIDEO_PATH="../PL_placas_ocr/tests/Placas_frente.mp4" python app.py
```

```powershell
$env:SOURCE = "video"; python app.py
$env:SOURCE = "video"; $env:VIDEO_PATH = "../PL_placas_ocr/tests/Placas_Atras.mp4"; python app.py
```

Clipes de teste disponíveis em `PL_placas_ocr/tests/` (gitignorados — arquivos
grandes, não versionados):

| Arquivo | Observação |
|---|---|
| `Placas_frente.mp4` | placas de frente, condição de luz normal |
| `Placas_Atras.mp4` | placas traseiras, condição de luz normal |
| `Placas_Noite.mp4` | **qualidade menor, filmado à noite** — usar para checar quanto a detecção/leitura degrada em baixa luz (ver também a correção de exposição em `PL_placas_ocr/app/pipeline.py`, Fase 6 do `PLANO_MELHORIA_MODELO.md`) |

`VIDEO_PATH` padrão já aponta para `Placas_Noite.mp4` (o caso mais difícil) —
troque para os outros dois via variável de ambiente conforme acima.

## Setup

```bash
# dependências do pipeline (detector + OCR) — mesmas de PL_placas_ocr
pip install -r ../PL_placas_ocr/requirements.txt

# dependências específicas deste diretório (streaming)
pip install -r requirements.txt
```

Precisa de `PL_placas_ocr/models/best.pt` presente (peso do detector já
treinado — ver "Modelos e pesos" em `PL_placas_ocr/README.md`).

## Rodando

### Modo `ipcam` (padrão, iteração local)

1. Instale um app de IP camera no celular (IP Webcam no Android, IP Camera
   Lite no iOS) e inicie a transmissão.
2. Edite `IPCAM_URL` em `app.py` com a URL do stream do celular (ex.:
   `http://100.x.x.x:8080/video`).
3. Rode:

   ```bash
   python app.py
   ```

4. Uma janela OpenCV abre com o vídeo anotado (caixa + texto lido). `q`
   para sair.

### Modo `webrtc` (demo com celular + navegador)

```bash
SOURCE=webrtc python app.py          # Linux/macOS
$env:SOURCE = "webrtc"; python app.py  # PowerShell
```

Depois, para expor pro celular via Tailscale (ver o cabeçalho de
`app.py` para o passo a passo completo):

```bash
sudo tailscale up
sudo tailscale serve --https 8443 localhost:8000
```

Abra a URL `https://[nome-da-maquina].ts.net:8443` no navegador do celular
(gere um QR code dessa URL para a apresentação). A UI (`index.html`) deixa
escolher câmera frontal/traseira e ajustar o limiar de confiança em tempo
real via slider, sem precisar reiniciar o stream.

### Variáveis de ambiente

| Variável | Padrão | Efeito |
|---|---|---|
| `SOURCE` | `ipcam` | `ipcam` ou `webrtc` (ver tabela acima). |
| `DEVICE` | `cuda` | `cuda` ou `cpu` — dispositivo do detector YOLO. |

## Diferenças em relação ao pipeline offline (`PL_placas_ocr`)

- **EasyOCR (fallback) desligado por padrão.** `Detector.__init__` usa
  `usar_easyocr=False` — tempo real prioriza latência, e o fast-plate-ocr
  sozinho já cobre ~90% de exact-match (ver
  `PLANO_MELHORIA_MODELO.md`). Passe `usar_easyocr=True` na construção do
  `Detector` se quiser reativar o fallback (mais preciso, mais lento).
- **Sem fusão temporal entre frames.** Cada frame é processado de forma
  independente — o mesmo veículo pode gerar leituras ligeiramente diferentes
  em frames consecutivos (mesmo comportamento documentado para
  `processar_video.py` em `PL_placas_ocr/GUIA_INFERENCIA.md`, seção 3).
- **Confiança do detector fixa na construção (`CONF_DETECTOR_BASE = 0.15`),
  filtro real por frame.** O slider da UI (ou o parâmetro `conf_threshold`
  em modo `ipcam`) ajusta `Pipeline.conf_minima` a cada frame, sem recarregar
  o modelo — só o limiar de exibição muda, a inferência do YOLO já roda com
  confiança baixa para sempre ter candidatos disponíveis.

## Troubleshooting

- **Latência de conexão alta / trava em "Connecting..." (modo webrtc):**
  verifique se está na mesma tailnet (celular e PC logados na mesma conta
  Tailscale). O STUN público é só fallback — a rota principal é a rede
  privada do Tailscale.
- **`Could not open stream` (modo ipcam):** confirme que o app de IP camera
  está rodando no celular e que `IPCAM_URL` bate com o IP/porta mostrados
  no app (pode mudar a cada reconexão de Wi-Fi).
- **Erro de import (`app.detector` não encontrado):** confirme que
  `PL_placas_ocr/` existe como pasta irmã de `Real_time/` (ver
  "Pré-requisito de layout" acima).
