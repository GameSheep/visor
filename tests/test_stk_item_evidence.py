import cv2
import numpy as np

from visor.games.supertuxkart.item_evidence import Encounter, energy_fill


def test_blue_meter_ignores_speedometer_and_missing_hud():
    hsv = np.zeros((240, 320, 3), np.uint8)
    assert energy_fill(hsv) is None
    hsv[202:213, 284:291] = (0, 0, 255)
    cv2.ellipse(hsv, (287,207), (23,23), 0, 0, 119, (24, 238, 233), 6)
    assert energy_fill(hsv) == 0
    cv2.ellipse(hsv, (287,207), (23,23), 0, 60, 117, (102, 224, 170), 6)
    assert 0.32 <= energy_fill(hsv) <= 0.56


def test_pickup_requires_approach_disappearance_and_sustained_gain():
    event = Encounter("small-nitro", 45, 0, min_lateral=0.4)
    event.samples = [(0.0,7,(161,95),0.1,6,2,True,None),
                     (0.12,4,(162,99),0.1,6,2,True,None),
                     (0.24,-1,None,0.3,6,2,True,None),
                     (0.36,-3,None,0.1,6,2,True,None)]
    assert event.outcome() == "uncertain"
    event.samples[-1] = (0.36,-3,None,0.3,6,2,True,None)
    assert event.outcome() == "pickup_evidence"
    event.ambiguous = True
    assert event.outcome() == "uncertain"
    event.min_lateral = 2
    assert event.outcome() == "passed_wide"


def test_banana_spin_with_braking_remains_uncertain():
    event = Encounter("banana", 45, 0, min_lateral=0.4)
    event.samples = [(0.0,7,(161,95),0.1,7,2,True,None),
                     (0.12,4,(162,99),0.1,7,2,True,None),
                     (0.24,-1,None,0.1,4,32,True,None),
                     (0.36,-3,None,0.1,4,28,False,None)]
    assert event.outcome() == "uncertain"
    event.samples[-1] = (0.36,-3,None,0.1,4,28,True,None)
    assert event.outcome() == "probable_banana_hit"
