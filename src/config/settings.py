"""Configuração da aplicação. Toda constante de detecção mora aqui —
calibrar o sistema é editar JSON, nunca código."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

log = logging.getLogger(__name__)


class ConfigError(Exception):
    """Erro de configuração legível para o usuário final (vai para a UI)."""


# Tradução dos tipos de erro mais comuns do pydantic para uma explicação em
# português, sem jargão (nada de "extra_forbidden" nem link para a doc do
# pydantic). Quem lê essa mensagem é um técnico instalador, não programador.
_PYDANTIC_ERROR_TRANSLATIONS: dict[str, str] = {
    "extra_forbidden": "campo desconhecido",
    "missing": "campo obrigatório ausente",
    "float_parsing": "valor deve ser um número",
    "int_parsing": "valor deve ser um número",
    "bool_parsing": "valor deve ser verdadeiro ou falso",
    "greater_than": "valor fora da faixa permitida",
    "greater_than_equal": "valor fora da faixa permitida",
    "less_than": "valor fora da faixa permitida",
    "less_than_equal": "valor fora da faixa permitida",
}


def _format_error_loc(loc: tuple) -> str:
    """Formata o caminho de um erro (ex.: ('guards', 'min_person_px')) como
    'guards.min_person_px', legível para quem não é programador."""
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            parts.append(str(item))
    return ".".join(parts)


def format_validation_error(exc: ValidationError) -> str:
    """Converte um ValidationError do pydantic (a lista estruturada de
    exc.errors(), não o __str__ cru) em texto em português, uma linha por
    erro, no formato 'campo: explicação'. Nunca deixa vazar jargão do
    pydantic (tipos como 'extra_forbidden') nem o link para a doc."""
    lines: list[str] = []
    for err in exc.errors():
        field = _format_error_loc(err.get("loc", ()))
        err_type = err.get("type", "")
        if err_type == "value_error":
            # Erro de um @field_validator com raise ValueError(...) — a
            # mensagem do próprio validador já está em português.
            explanation = str(err.get("msg", "")).removeprefix("Value error, ")
        else:
            explanation = _PYDANTIC_ERROR_TRANSLATIONS.get(
                err_type, "valor inválido"
            )
        lines.append(f"{field}: {explanation}" if field else explanation)
    return "\n".join(lines)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StoreConfig(_Strict):
    id: str
    name: str
    # Número do cliente/loja (opcional). Quando o revendedor opera vários
    # mercados e todos os alertas caem no MESMO grupo de revisão, o número
    # deixa claro de qual loja veio cada alerta, pra encaminhar pro grupo
    # certo. Ex.: "Mercado Julie #1". 0/None = sem número (loja única).
    numero: int | None = None

    @property
    def display_name(self) -> str:
        """Nome que aparece no alerta: 'Mercado Julie #1' se houver número,
        senão só 'Mercado Julie'."""
        if self.numero:
            return f"{self.name} #{self.numero}"
        return self.name


class TelegramConfig(_Strict):
    bot_token: str = ""
    chat_id: str = ""
    # Master switch de envio ao Telegram. True (padrão) = manda os alertas
    # normalmente. False = MODO SILENCIOSO: o sistema continua rodando e
    # gravando tudo na aba Eventos, mas não envia NADA no grupo (nem
    # ocultação, nem câmera offline). É o "modo teste" para calibrar/treinar
    # sem assustar a loja com alerta errado (bug de campo 23/jul). Distinto de
    # `configured` (ter credenciais): desligar não é o mesmo que estar sem token.
    enabled: bool = True
    send_photo: bool = True
    send_clip: bool = True
    rate_limit_per_min: int = Field(default=15, gt=0)
    # Intervalo mínimo (segundos) entre alertas DA MESMA câmera. Trava
    # anti-enxurrada por câmera (ver src/alerts/rate_gate.py): depois que uma
    # câmera alerta, ela fica muda por este tempo, não importa quantas pessoas
    # disparem nela. 0 desliga. Padrão 90s: em campo (21/jul) 6 câmeras de teto
    # geraram 300+ mensagens numa tarde; este teto corta a enxurrada sem
    # depender de distinguir furto (inviável nessas câmeras de teto).
    min_seconds_between_alerts: float = Field(default=90.0, ge=0.0)


class InferenceConfig(_Strict):
    device: str = "openvino"  # openvino | onnx | cpu
    person_model: str = "models/yolo11n.pt"
    pose_model: str = "models/yolo11n-pose.pt"
    detect_size: int = Field(default=640, ge=32)
    pose_on_crop: bool = True
    workers: int = Field(default=2, ge=1)
    detect_bags: bool = True


class Weights(_Strict):
    dwell: float = Field(default=0.70, ge=0.0, le=1.0)
    approach: float = Field(default=0.25, ge=0.0, le=1.0)
    vanish: float = Field(default=0.55, ge=0.0, le=1.0)
    retract: float = Field(default=0.15, ge=0.0, le=1.0)


class ZoneWeights(_Strict):
    waist: float = Field(default=1.00, ge=0.0, le=2.0)
    torso: float = Field(default=0.95, ge=0.0, le=2.0)
    back_waist: float = Field(default=1.05, ge=0.0, le=2.0)
    bag: float = Field(default=1.00, ge=0.0, le=2.0)


class Geometry(_Strict):
    waist_y: tuple[float, float] = (-0.45, 0.25)
    waist_x: tuple[float, float] = (0.10, 0.85)
    torso_y: tuple[float, float] = (0.15, 0.85)
    torso_x_max: float = 0.55
    reach_y_min: float = 0.9
    reach_x_min: float = 0.95


class Guards(_Strict):
    kp_conf_min: float = Field(default=0.35, ge=0.0, le=1.0)
    pose_quality_min: float = Field(default=0.40, ge=0.0, le=1.0)
    min_person_px: int = Field(default=120, gt=0)
    vanish_grace_seconds: float = Field(default=0.4, gt=0)
    vanish_max_seconds: float = Field(default=3.0, gt=0)
    gap_frames: int = Field(default=2, ge=0)
    track_lost_seconds: float = Field(default=2.0, gt=0)


class PanicConfig(_Strict):
    """Modo caixa: as duas mãos acima da cabeça por N segundos → alerta de
    pânico (assalto). Ver src/detection/panic.py."""
    hold_seconds: float = Field(default=2.0, gt=0)
    cooldown_seconds: float = Field(default=30.0, gt=0)
    wrist_conf_min: float = Field(default=0.30, ge=0.0, le=1.0)
    track_lost_seconds: float = Field(default=2.0, gt=0)
    # Referência de "altura da cabeça" quando a pessoa está de costas (nariz
    # oculto): fração da largura dos ombros acima da linha deles. Ver
    # src/detection/panic.py::_linha_da_cabeca.
    head_above_shoulder: float = Field(default=0.5, ge=0.0, le=2.0)
    # Detecção de pânico com a pessoa DE COSTAS. ON por padrão: a câmera do
    # caixa costuma ficar atrás da pessoa, na altura dela, e aí de costas é o
    # caso principal. Guardas de "em pé" e da margem protegem câmera de teto.
    # Ver src/detection/panic.py.
    detectar_de_costas: bool = True
    # Quão acima da cabeça as duas mãos precisam estar (fração da largura dos
    # ombros). DEFAULT 0 (desligado): qualquer valor > 0 depende da câmera e
    # bloqueou o gesto real num fisheye (28/nov). Liga-se medido, por câmera.
    # Ver src/detection/panic.py.
    maos_acima_margem: float = Field(default=0.0, ge=0.0, le=2.0)


class WeaponConfig(_Strict):
    """Detecção de arma DENTRO do alerta de pânico (gated). Só roda quando o
    gesto de mãos acima dispara — nunca no dia a dia — então não gera alarme
    falso com celular. OFF por padrão; o modelo carrega só quando ligado.
    Ver src/detection/weapon.py."""
    enabled: bool = False
    model: str = "models/weapon.pt"
    threshold: float = Field(default=0.40, ge=0.0, le=1.0)


class DetectionConfig(_Strict):
    # "ocultacao" (padrão): detecta gesto de esconder produto (câmera de sala).
    # "panico": modo caixa — mãos acima da cabeça por 2s dispara alerta de
    # assalto. Gesto claro, funciona bem de qualquer ângulo (o detector de
    # furto de teto se mostrou inviável; ver memória de 29/jul).
    mode: str = "ocultacao"
    panic: PanicConfig = Field(default_factory=PanicConfig)
    weapon: WeaponConfig = Field(default_factory=WeaponConfig)
    threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    dwell_seconds: float = Field(default=1.2, gt=0)
    window_seconds: float = Field(default=3.0, gt=0)
    cooldown_seconds: float = Field(default=30.0, gt=0)
    # "Botao de sensibilidade" da calibracao. True (conservador): so alerta
    # quando a mao chegou vindo da prateleira ou o punho sumiu na zona — quase
    # nao da alarme falso, mas deixa passar gesto sutil. False (sensivel):
    # basta a mao permanecer na zona de ocultacao — pega os sutis, ao custo de
    # mais alarme falso. O ponto certo se mede com video real (sweep).
    require_approach_or_vanish: bool = True
    # Modo SEQUÊNCIA (o mais estrito) — resposta ao falso-positivo de campo
    # "virei de costas e disparou". Quando True, a ocultação SÓ vale se a mão
    # veio de um reach à prateleira ANTES (o "pegar produto" da cadeia furto):
    # exige a sequência reach->ocultar, e o `vanish` sozinho deixa de disparar.
    # Mata "virar de costas" (punho some sem reach) e "passar na área" (dwell
    # sem reach), ao custo de perder o gesto que já nasce junto ao corpo. Fica
    # OFF por padrão: só se liga depois de medir detecção×falso em vídeo real
    # da câmera na altura certa (a de teto continua sendo muralha à parte).
    require_approach_before_conceal: bool = False
    weights: Weights = Field(default_factory=Weights)
    zone_weights: ZoneWeights = Field(default_factory=ZoneWeights)
    geometry: Geometry = Field(default_factory=Geometry)
    guards: Guards = Field(default_factory=Guards)

    @model_validator(mode="after")
    def _mode_valido(self) -> "DetectionConfig":
        if self.mode not in ("ocultacao", "panico"):
            raise ValueError(
                f"detection.mode inválido: '{self.mode}'. Use 'ocultacao' ou 'panico'."
            )
        return self

    @model_validator(mode="after")
    def _cooldown_covers_window(self) -> "DetectionConfig":
        """O cooldown precisa ser pelo menos tão longo quanto a janela
        deslizante de observações do punho. Se fosse mais curto, uma pessoa
        poderia reentrar na zona logo depois do cooldown expirar e ainda
        encontrar, na janela, observações (approach) do episódio que acabou
        de disparar — reabrindo o vazamento que o gate approach-ou-vanish
        existe para eliminar."""
        if self.cooldown_seconds < self.window_seconds:
            raise ValueError(
                "cooldown_seconds precisa ser maior ou igual a window_seconds "
                f"(recebido cooldown_seconds={self.cooldown_seconds}, "
                f"window_seconds={self.window_seconds}): um cooldown mais "
                "curto que a janela permite reprocessar observações antigas "
                "do punho assim que o cooldown expira, causando um segundo "
                "disparo espúrio"
            )
        return self


class EvidenceConfig(_Strict):
    dir: str = "evidence"
    retention_days: int = Field(default=30, ge=1)
    clip_pre_seconds: float = 2.0
    clip_post_seconds: float = 4.0


class WatchdogConfig(_Strict):
    offline_after_seconds: float = 30.0
    notify: bool = True


Polygon = list[tuple[float, float]]


class CameraConfig(_Strict):
    name: str
    rtsp_url: str
    enabled: bool = True
    target_fps: float = Field(default=5.0, gt=0, le=30)
    zones: list[Polygon] = Field(default_factory=list)
    overrides: dict[str, Any] = Field(default_factory=dict)

    @field_validator("zones")
    @classmethod
    def _check_zones(cls, zones: list[Polygon]) -> list[Polygon]:
        for poly in zones:
            if len(poly) < 3:
                raise ValueError("cada zona precisa de pelo menos 3 pontos")
            for x, y in poly:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(
                        "pontos da zona devem estar em coordenadas normalizadas (0 a 1)"
                    )
        return zones

    def effective_detection(self, base: DetectionConfig) -> DetectionConfig:
        """Aplica os overrides desta câmera sobre a configuração global.
        Câmera de teto e câmera lateral não compartilham o mesmo limiar —
        é isso que torna a calibração por câmera possível.

        Sempre devolve um DetectionConfig independente: mesmo sem overrides,
        devolve uma cópia profunda de `base`, nunca o objeto global por
        referência — do contrário, código que mutasse o retorno corromperia
        silenciosamente o default compartilhado por todas as câmeras."""
        if not self.overrides:
            return base.model_copy(deep=True)
        merged = _deep_merge(base.model_dump(), self.overrides)
        try:
            det, ignorados = _construir_tolerando_desconhecidos(DetectionConfig, merged)
        except ValidationError as e:
            raise ConfigError(
                f"overrides inválidos na câmera '{self.name}':\n"
                f"{format_validation_error(e)}"
            ) from e
        if ignorados:
            log.warning(
                "overrides da câmera '%s' com campos desconhecidos ignorados "
                "(de versão anterior): %s", self.name, ", ".join(ignorados))
        return det


def _deep_merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _remover_campo(data: dict, loc: tuple) -> bool:
    """Remove o campo apontado por `loc` (ex.: ('detection','weapon','crop_margin'))
    de `data`, entrando na estrutura. True se removeu."""
    cur: Any = data
    for step in loc[:-1]:
        try:
            cur = cur[step]
        except (KeyError, IndexError, TypeError):
            return False
    ultimo = loc[-1]
    if isinstance(cur, dict) and ultimo in cur:
        del cur[ultimo]
        return True
    return False


def _construir_tolerando_desconhecidos(model_cls, data: dict):
    """Constrói o modelo pydantic. Se a ÚNICA coisa errada forem CAMPOS
    DESCONHECIDOS (config gravado por uma versão anterior, ou por outra mão),
    remove esses campos e tenta de novo — em vez de derrubar o app inteiro
    numa loja por causa de uma chave sobrando.

    Erro de verdade (tipo errado, valor fora da faixa, campo obrigatório
    ausente) continua sendo fatal: esse é problema real que precisa ser visto.

    Devolve (instância, lista_de_campos_ignorados). `data` é modificado no
    lugar (os campos desconhecidos saem). Reergue ValidationError se sobrar
    qualquer erro que não seja campo desconhecido."""
    try:
        return model_cls(**data), []
    except ValidationError as e:
        desconhecidos = [x for x in e.errors() if x.get("type") == "extra_forbidden"]
        outros = [x for x in e.errors() if x.get("type") != "extra_forbidden"]
        if not desconhecidos or outros:
            raise
        ignorados = []
        for err in desconhecidos:
            loc = err.get("loc", ())
            if _remover_campo(data, loc):
                ignorados.append(_format_error_loc(loc))
        # se remover expôs um erro real (raro), o ValidationError sobe daqui
        return model_cls(**data), ignorados


class AppConfig(_Strict):
    store: StoreConfig
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    watchdog: WatchdogConfig = Field(default_factory=WatchdogConfig)
    cameras: list[CameraConfig] = Field(default_factory=list)

    @field_validator("cameras")
    @classmethod
    def _unique_names(cls, cams: list[CameraConfig]) -> list[CameraConfig]:
        seen: set[str] = set()
        for c in cams:
            if c.name in seen:
                raise ValueError(f"nome de câmera duplicado: '{c.name}'")
            seen.add(c.name)
        return cams

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"arquivo de configuração não encontrado: {p}")
        try:
            # utf-8-sig (não utf-8): tolera o BOM que o Bloco de Notas do
            # Windows adiciona ao salvar — o revendedor edita o config.json na
            # mão, e sem isso o Notepad quebraria o sistema com "Unexpected BOM".
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as e:
            raise ConfigError(f"JSON inválido em {p}: {e}") from e
        try:
            cfg, ignorados = _construir_tolerando_desconhecidos(cls, data)
        except ValidationError as e:
            raise ConfigError(
                f"configuração inválida em {p}:\n{format_validation_error(e)}"
            ) from e
        if ignorados:
            # Campo de uma versão anterior do sistema (ex.: um bloco `weapon`
            # antigo) não pode travar o app numa loja. Ele é ignorado, com
            # aviso, e some do arquivo no próximo save (a UI regrava limpo).
            # Erro de tipo/valor continua fatal — esse é problema de verdade.
            log.warning("campos desconhecidos ignorados no config %s "
                        "(de versão anterior): %s", p, ", ".join(ignorados))
        # Validar os overrides já na carga: um erro real neles (tipo/valor)
        # tem que aparecer agora, não muito depois quando algum módulo chamar
        # effective_detection() — com o técnico instalador já longe.
        for camera in cfg.cameras:
            camera.effective_detection(cfg.detection)
        return cfg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
