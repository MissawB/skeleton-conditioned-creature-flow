import numpy as np
from data.axl.regions import FRONT, HEAD, HIND, LIMB, TAIL, TRUNK, UNKNOWN, WING, name_regions


def _regions(names, extra=0):
    return dict(zip(names, name_regions(names, len(names) + extra)[:len(names)].tolist()))


def test_name_regions_of_a_quadruped_rig():
    r = _regions(["Root_M", "backHip_R", "backKnee_R", "Tail0_M", "Spine1_M", "Chest_M", "frontRump_R", "frontHip_R",
                  "frontKnee_R", "Neck_M", "Head_M", "Jaw_M", "Ear_R", "joint1"])
    assert r["Root_M"] == r["Spine1_M"] == r["Chest_M"] == r["Neck_M"] == TRUNK
    assert r["backHip_R"] == r["backKnee_R"] == HIND
    assert r["frontRump_R"] == r["frontHip_R"] == r["frontKnee_R"] == FRONT
    assert r["Tail0_M"] == TAIL and r["Head_M"] == r["Jaw_M"] == r["Ear_R"] == HEAD and r["joint1"] == UNKNOWN


def test_name_regions_of_a_humanoid_rig():
    r = _regions(["mixamorig_Hips", "mixamorig_Spine1", "mixamorig_Head", "mixamorig_LeftShoulder", "mixamorig_LeftForeArm",
                  "mixamorig_LeftHandIndex1", "Index_finger0_L", "mixamorig_LeftUpLeg", "mixamorig_LeftToeBase", "Left_elbow"])
    assert r["mixamorig_Hips"] == r["mixamorig_Spine1"] == TRUNK and r["mixamorig_Head"] == HEAD
    assert r["mixamorig_LeftShoulder"] == r["mixamorig_LeftForeArm"] == r["mixamorig_LeftHandIndex1"] == FRONT
    assert r["Index_finger0_L"] == r["Left_elbow"] == FRONT
    assert r["mixamorig_LeftUpLeg"] == r["mixamorig_LeftToeBase"] == HIND


def test_name_regions_of_a_bird_and_an_insect():
    r = _regions(["hero_core1", "hero_wing_right_01", "hero_neck_base", "hero_head", "hero_Rthigh", "hero_Lknee1",
                  "hero_Rfeet1", "hero_tail01"])
    assert r["hero_wing_right_01"] == WING and r["hero_head"] == HEAD and r["hero_tail01"] == TAIL
    assert r["hero_Rthigh"] == r["hero_Lknee1"] == r["hero_Rfeet1"] == HIND
    assert r["hero_core1"] == r["hero_neck_base"] == TRUNK
    r = _regions(["thorax_jnt_36", "l_antenna_jnt01_11", "r_mandibre_jnt01_5", "r_wing_jnt01_38", "l_foreleg_jnt01_49",
                  "l_midleg_jnt01_55", "r_hindleg_jnt02_60", "abdomen_jnt01_32"])
    assert r["l_antenna_jnt01_11"] == r["r_mandibre_jnt01_5"] == HEAD and r["r_wing_jnt01_38"] == WING
    assert r["l_foreleg_jnt01_49"] == FRONT and r["r_hindleg_jnt02_60"] == HIND and r["l_midleg_jnt01_55"] == LIMB
    assert r["thorax_jnt_36"] == r["abdomen_jnt01_32"] == TRUNK


def test_name_regions_reads_words_not_letters():
    r = _regions(["LeftForeArm", "RearLeg", "Hearth", "Earring"])
    assert r["LeftForeArm"] == FRONT and r["RearLeg"] == HIND           # "forearm" holds "ear", "rear" too
    assert r["Hearth"] == UNKNOWN


def test_name_regions_leaves_the_annex_joints_unknown():
    regions = name_regions(["Head", "Spine"], 5)
    assert regions.dtype == np.int8 and regions.tolist() == [HEAD, TRUNK, UNKNOWN, UNKNOWN, UNKNOWN]
