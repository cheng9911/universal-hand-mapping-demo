from pathlib import Path
import numpy as np

ARCHIVE = Path('/home/rocos/sia/universal-hand-mapping/work')
# Every row uses a single sequence and camera from a distinct held-out subject.
ROWS = (
    ('A', 10, 'test/Capture0/ROM03_LT_No_Occlusion', 16334, 16544),
    ('B', 11, 'test/Capture1/ROM09_Interaction_Fingers_Touching', 30567, 30777),
    ('C', 24, 'test/Capture5/0287_pointingtowardsfeatures', 52503, 53043),
    ('D', 25, 'test/Capture6/0271_dh_leftfingercountindexpoint', 46307, 46892),
    ('E', 26, 'test/Capture7/0389_dh_nontouchROM', 58988, 59618),
)

def selected_rows(data):
    for name,person,sequence,start,end in ROWS:
        mask = ((data['usage']=='test_unseen') & (data['subject']==person) &
                (data['sequence']==sequence) & (data['frame']>=start) & (data['frame']<=end))
        indices = np.flatnonzero(mask)
        assert len(indices)>=7 and np.all(np.diff(data['frame'][indices])>0)
        yield name,person,sequence,indices
