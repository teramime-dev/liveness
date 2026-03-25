"""
Constants for liveness detection: landmarks and edges definition
"""

# LIP_40 landmarks (40 nodes)
LIP_40 = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91,
          95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311,
          312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]

# CHIN landmarks (17 nodes)
CHIN_CENTER = [152, 148, 176, 377, 400]
CHIN_LEFT = [132, 58, 172, 136, 150, 149]
CHIN_RIGHT = [361, 288, 397, 365, 379, 378]
CHIN = CHIN_CENTER + CHIN_LEFT + CHIN_RIGHT

# All landmarks (57 nodes)
ALL_LANDMARKS = LIP_40 + CHIN

# Mapping from original MediaPipe index to our 57-node index
LANDMARK_TO_IDX = {lm: i for i, lm in enumerate(ALL_LANDMARKS)}

# Key landmark indices in our 57-node system
# 61 and 291 are lip corners used for scale normalization
IDX_61 = LANDMARK_TO_IDX[61]   # Left lip corner
IDX_291 = LANDMARK_TO_IDX[291] # Right lip corner

# Indices for LIP_40 in our system (0-39)
LIP_40_INDICES = list(range(40))

# Indices for CHIN in our system (40-56)
CHIN_CENTER_INDICES = list(range(40, 45))
CHIN_LEFT_INDICES = list(range(45, 51))
CHIN_RIGHT_INDICES = list(range(51, 57))
CHIN_INDICES = list(range(40, 57))

# Edge definitions (using our 57-node indices)
# These will be populated based on the edge_index from data
NUM_NODES = 57
NUM_EDGES = 68

# Edge group names for prior weighting
EDGE_GROUPS = {
    'LIP_OUTER': 0,
    'LIP_INNER': 1,
    'LIP_OUTER_INNER': 2,
    'LIP_CORNER': 3,
    'CHIN': 4,
    'CHIN_LIP': 5,
}

# Prior weights for E_local (Stage 2)
PRIOR_WEIGHTS = {
    'LIP_OUTER': 1.0,
    'LIP_INNER': 1.0,
    'LIP_OUTER_INNER': 0.6,
    'LIP_CORNER': 0.6,
    'CHIN': 0.2,
    'CHIN_LIP': 0.05,
    'ALIGN': 0.3,
}
