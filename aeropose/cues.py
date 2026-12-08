"""Coaching-cue library: (asana, joint kind, direction) -> (what went wrong, how to improve).

direction 'more' = learner's joint angle is LARGER than the reference, 'less' = SMALLER.
Angle meanings:  elbow/knee 180 = straight | shoulder = arm-to-torso (0 along body, 180 overhead)
                 hip = torso-to-thigh (180 = open/flat)  | ankle = shin-to-foot | neck = ear-shoulder-hip.

!!! DRAFT TEXT. Every cue below must be reviewed and edited by a qualified yoga instructor before real users see it.
    Keep wording simple and safe; never promise medical benefits. Add asanas by copying an entry.
"""

GENERIC = {
    "elbow": {"more": ("Your {j} is straighter than in the reference.", "Soften the elbow slightly and keep it relaxed rather than locked."),
              "less": ("Your {j} is more bent than in the reference.", "Lengthen the arm a little to match the reference shape, without locking the joint.")},
    "knee": {"more": ("Your {j} is straighter than in the reference.", "Bend the knee a little to match the reference, keeping the thigh muscles active."),
             "less": ("Your {j} is more bent than in the reference.", "Extend the knee a little further, without locking it.")},
    "shoulder": {"more": ("Your arm on the {j} side is further from your torso than in the reference.", "Bring the upper arm slightly closer to the body and keep the shoulder relaxed away from the ear."),
                 "less": ("Your arm on the {j} side is closer to your torso than in the reference.", "Move the arm a little further away from the body, keeping the shoulder relaxed.")},
    "hip": {"more": ("Your {j} is more open (less folded) than in the reference.", "Fold or hinge a little more at the hips to match the reference."),
            "less": ("Your {j} is more folded than in the reference.", "Open the hips a little and lengthen the torso to match the reference.")},
    "ankle": {"more": ("Your foot on the {j} side is more pointed than in the reference.", "Relax the foot and bring the toes slightly toward the shin."),
              "less": ("Your foot on the {j} side is more flexed than in the reference.", "Release the foot slightly so the toes move a little away from the shin.")},
    "neck": {"more": ("Your head/neck alignment on the {j} side differs from the reference (wider angle).", "Lengthen the back of the neck and line your head up with your spine, as in the reference."),
             "less": ("Your head/neck alignment on the {j} side differs from the reference (narrower angle).", "Lengthen the back of the neck and avoid dropping or tilting the head back.")},
}

ASANA = {
    "bhujangasana": {
        "key_points": ["Keep hips and thighs grounded.", "Lift the chest using the back muscles, not by pushing hard with the arms.",
                       "Keep the shoulders away from the ears and the back of the neck long."],
        "elbow": {"more": ("Your {j} is straighter (more locked) than in the reference.", "Keep a soft bend in the elbows and draw them toward your ribs; lift with your back muscles rather than pushing up with your arms."),
                  "less": ("Your {j} is more bent than in the reference.", "Press your palms gently into the floor and lengthen the arms a little so the chest lifts, without locking the elbows.")},
        "shoulder": {"more": ("Your {j} arm is further from your torso than in the reference.", "Draw your elbows in toward your ribs and roll the shoulders back and down, away from your ears."),
                     "less": ("Your {j} arm is tucked closer to your torso than in the reference.", "Let the elbows soften slightly out from the ribs and keep the shoulders relaxed and wide.")},
        "hip": {"more": ("Your {j} is flatter than in the reference, so the chest is lifting less.", "Lift your chest a little higher using your back muscles while keeping the pubic bone and thighs on the floor."),
                "less": ("Your {j} is more folded than in the reference, so you may be lifting or arching higher than the reference.", "Ease back a little. Keep the hips and thighs grounded and lift only as high as feels comfortable for your lower back.")},
        "neck": {"more": ("Your head/neck position on the {j} side is more upright than in the reference.", "Keep the back of the neck long and the gaze slightly forward; avoid pulling the chin in or tucking the head."),
                 "less": ("Your head/neck on the {j} side is tilted back more than in the reference.", "Lengthen the back of the neck and bring your gaze forward instead of tipping the head back.")},
    },
    "tadasana": {
        "key_points": ["Feet grounded with weight spread evenly.", "Thighs engaged, knees soft rather than locked.",
                       "Shoulders relaxed, spine tall."],
        "knee": {"more": ("Your {j} is straighter than in the reference.", "Keep the thigh muscles active but avoid locking the knee; a micro-bend is fine."),
                 "less": ("Your {j} is more bent than in the reference.", "Stand taller and engage the thigh muscles to straighten the knee gently.")},
    },
}

DISCLAIMER = ("These suggestions are generated automatically by comparing your video with one reference video. "
              "They are not medical advice. Stop if you feel pain and check with a qualified instructor.")
