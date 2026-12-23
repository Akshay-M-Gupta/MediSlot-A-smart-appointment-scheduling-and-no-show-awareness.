import math,random
FEATURE_NAMES=['lead_days','prior_missed_demo','reminder','morning','weekday']
def generate(n=1200,seed=42):
    r=random.Random(seed);rows=[];labels=[]
    for _ in range(n):
        lead=r.randint(0,90);miss=r.randint(0,4);rem=r.randint(0,1);morning=r.randint(0,1);weekday=r.randint(0,4)
        # Fabricated relationships for classroom demonstration, not clinical evidence.
        z=-2.6+.026*lead+.4*miss-.75*rem+.2*morning+.13*weekday
        probability=1/(1+math.exp(-z))
        rows.append([lead,miss,rem,morning,weekday]);labels.append(int(r.random()<probability))
    return rows,labels
