from .transformer_encoder_with_pair import TransformerEncoderWithPair
from .unimol import UniMolModel
# Choose the appropriate model architecture:
#   - Use protein_ranking_go for sequence-based model
#   - Or comment the line above and uncomment the line below for structure-based (SaProt) model
from .protein_ranking_go import ProteinRankingModel
# from .protein_ranking_go_saprot import ProteinRankingModel



