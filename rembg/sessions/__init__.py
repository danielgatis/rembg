from .atlascloud import AtlasCloudSession
from .base import BaseSession
from .ben3 import Ben3Session
from .ben_custom import BenCustomSession
from .birefnet_cod import BiRefNetSessionCOD
from .birefnet_dis import BiRefNetSessionDIS
from .birefnet_dynamic import BiRefNetSessionDynamic
from .birefnet_general import BiRefNetSessionGeneral
from .birefnet_general_fp16 import BiRefNetSessionGeneralFP16
from .birefnet_general_lite import BiRefNetSessionGeneralLite
from .birefnet_hrsod import BiRefNetSessionHRSOD
from .birefnet_massive import BiRefNetSessionMassive
from .birefnet_portrait import BiRefNetSessionPortrait
from .bria_rmbg import BriaRmBgSession
from .dis_anime import DisSession
from .dis_custom import DisCustomSession
from .dis_general_use import DisSession as DisSessionGeneralUse
from .sam import SamSession
from .silueta import SiluetaSession
from .u2net import U2netSession
from .u2net_cloth_seg import Unet2ClothSession
from .u2net_custom import U2netCustomSession
from .u2net_human_seg import U2netHumanSegSession
from .u2netp import U2netpSession
from .withoutbg import WithoutBgSession

# Every available session, in the order the interfaces list them.
sessions_class: list[type[BaseSession]] = [
    BiRefNetSessionGeneral,
    BiRefNetSessionGeneralLite,
    BiRefNetSessionGeneralFP16,
    BiRefNetSessionPortrait,
    BiRefNetSessionDIS,
    BiRefNetSessionHRSOD,
    BiRefNetSessionCOD,
    BiRefNetSessionMassive,
    BiRefNetSessionDynamic,
    DisSession,
    DisCustomSession,
    DisSessionGeneralUse,
    SamSession,
    SiluetaSession,
    Unet2ClothSession,
    U2netCustomSession,
    U2netHumanSegSession,
    U2netSession,
    U2netpSession,
    BriaRmBgSession,
    Ben3Session,
    BenCustomSession,
    WithoutBgSession,
    AtlasCloudSession,
]

sessions: dict[str, type[BaseSession]] = {cls.name(): cls for cls in sessions_class}

sessions_names = list(sessions.keys())

# Sessions that can be constructed from a model name alone, with no credential.
# Interfaces that build a session on the user's behalf (the web UI, the HTTP
# endpoint) should offer these rather than every registered name.
sessions_names_no_credentials = [
    name for name, cls in sessions.items() if not cls.requires_credentials()
]

# Sessions backed by a downloadable local model file. `rembg d` iterates these,
# so remote backends do not show up as a download that does nothing.
sessions_names_downloadable = [name for name, cls in sessions.items() if cls.is_local()]
