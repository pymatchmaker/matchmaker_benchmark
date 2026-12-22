"""Causal reporter combining tracker history, CNN evidence and recent harmonic changes."""
from collections import deque
from pathlib import Path
import numpy as np
from numba import njit
from scipy.fft import rfft
from reporter import Report2Online


@njit(cache=True)
def advance(x, bias, trees):
    steps = -1
    # Compare each adjacent pair of chords to the strongest rise in either new hop.
    scale = max(.01, x[-12], x[-11])
    for h in range(len(bias)):
        logit = bias[h]
        for tree in trees[h]:
            j = 0
            while tree[j, 2] != 0:
                col, threshold, left, right, _ = tree[j]
                j = int(left) if x[int(col)] <= threshold else int(right)
            logit += tree[j, 4]
        probability = 1. / (1. + np.exp(-logit))
        if 1 <= h <= 3:
            j = len(x) - 8 + 2*h
            new = max(x[j], x[j+1])
            old = max(x[j-2], x[j-1])
            probability += .15 * (new - old) / scale
        steps += probability > .45
    return steps if steps < 4 else max(steps, int(x[1]))


class AudioReporter:
    def __init__(self, on, pitches, offsets):
        with np.load(Path(__file__).with_suffix('.npz')) as data:
            self.bias, self.trees = data['bias'], data['trees']
        self.base = Report2Online(on, w_geom=.65, geom_tau=2.5)
        self.on, self.pitches, self.offsets = on, pitches, offsets
        self.frames = deque(maxlen=7)
        self.events = deque([(0,0)]*17, maxlen=17)
        self.prev = self.frame = -1
        self.started = False
        self.beat = on[0]

    def position(self):
        return self.beat

    def push(self, index, activation, flux):
        self.base.push(index)
        self.frame += 1
        if index >= 0 and index != self.prev:
            self.events.append((self.frame,index))
            self.started = True
        self.prev = index
        if not self.frames:
            self.frames.extend([activation.copy()]*6)
        self.frames.appendleft(activation.copy())
        on, O, P = self.on, self.offsets, self.pitches
        t,k = self.events[-1]
        age = (self.frame-t)*.02
        last = len(on)-1
        def ix(i):
            return min(last,max(0,k+i))
        x = [age,np.searchsorted(on,self.base.position())-k,not self.started,on[k]%1,k==0,k==last]
        for i in range(-1,5):
            pos = ix(i)
            x.extend((on[ix(i+1)]-on[pos],O[pos+1]-O[pos]))
        for h in (1,2,3,4,8,16):
            u,j = self.events[-1-h]
            dt,db = (t-u)*.02,on[k]-on[j]
            speed = min(12,max(0,db/max(dt,.001)))
            x.extend((dt,db,k-j,speed))
            for i in (1,2,3):
                expect = (on[ix(i)]-on[k])/max(speed,.001)
                x.extend((expect-age,(age+.13)/max(expect,.001)))
        for h in (2,3,4):
            u,j = self.events[-1-h]
            v,i = self.events[-h]
            x.extend(((v-u)*.02,on[i]-on[j]))
        for lo,hi in ((0,1),(1,3),(3,7)):
            block = np.maximum.reduce([self.frames[i] for i in range(lo,hi)])
            x.extend((block.max(),block.sum()))
            for h in (-1,0,1,2):
                pos = ix(h)
                x.append(block[P[O[pos]:O[pos+1]]].max(initial=0))
        flux, newest = flux[:7], flux[7:]
        x.extend(flux.max(axis=1))
        x.extend(flux.mean(axis=1))
        for h in range(4):
            pos = ix(h)
            values = flux[:, P[O[pos]:O[pos+1]]].max(axis=1, initial=0)
            x.extend(values)
            x.extend((values.max(), values.argmax()))
        x.extend(newest.max(axis=1))
        x.extend(newest.mean(axis=1))
        for h in range(4):
            pos = ix(h)
            x.extend(newest[:, P[O[pos]:O[pos+1]]].max(axis=1, initial=0))
        step = advance(np.asarray(x,dtype='f4'),self.bias,self.trees)
        self.beat = on[ix(step)]


class HarmonicFlux:
    """One trailing spectrum per received hop. Use only samples already received."""
    def __init__(self, sr, hop):
        self.hop = hop
        self.window = np.hanning(3*hop).astype('f')
        self.audio = np.zeros(3*hop, dtype='f')
        hz = 440 * 2**((np.arange(88)-48)/12)
        self.bins = np.rint(hz[:,None]*np.arange(1,5)*4096/sr).astype(int)
        self.energy = deque([np.zeros(88, dtype='f')]*11, maxlen=11)

    def push(self, samples):
        self.audio[:-self.hop] = self.audio[self.hop:]
        self.audio[-self.hop:] = samples
        spec = np.abs(rfft(self.audio*self.window, 4096))
        self.energy.append(np.log1p(spec[self.bins]).mean(axis=1))
        # The stream stamps the second hop at zero. The newest two hops are separate features.
        e = np.asarray(self.energy)
        return np.maximum(0, e[2:]-e[:-2])
