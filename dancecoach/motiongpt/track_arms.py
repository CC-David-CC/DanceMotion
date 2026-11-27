"""Track bilateral upper-arm elevation in the unmodified free-root Step 66 mannequin."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--elbows",action="store_true")
parser.add_argument("--lateral", action="store_true", help="Use the side-step clip and track frontal hip angle and knee flexion.")
parser.add_argument("--hip-pitch", action="store_true", help="Include generated thigh pitch in the lateral trial.")
parser.add_argument("--kimodo", action="store_true", help="Track the upstream SOMA run-and-leap using the limb controller at 20 Hz.")
parser.add_argument("--kimodo-walk-turn", action="store_true", help="Use the packaged two-prompt SOMA30 walk and turn as the reference.")
parser.add_argument("--initial-forward-speed", action="store_true", help="Initialize the Kimodo trial with the first source interval's forward pelvis speed.")
parser.add_argument("--moving-ankle-reference",action="store_true",help="Use ankle velocity feedback relative to the Kimodo pelvis forward speed.")
parser.add_argument("--ankle-balance", action="store_true", help="Correct sagittal pelvis drift using ankle servos during the Kimodo trial.")
parser.add_argument("--support-lean", action="store_true", help="Steer lumbar pitch toward the measured sole center of pressure.")
parser.add_argument("--quadratic-lean-taper",action="store_true",help="Use a quadratic bilateral reach taper for lumbar pressure feedback.")
parser.add_argument("--reach-aware-lean",action="store_true",help="Taper lumbar pressure feedback across the standing controller's bilateral reach range.")
parser.add_argument("--forward-balance-lean", action="store_true", help="Blend lumbar pressure feedback as the center of mass moves toward the toes.")
parser.add_argument("--pelvis-feedback", action="store_true", help="Distribute a pitch correction through load-bearing hip actuators.")
parser.add_argument("--start-in-pose", action="store_true", help="Initialize the limbs at the first Kimodo command and lower the lowest sole to the floor.")
parser.add_argument("--source-lean", action="store_true", help="Add Kimodo chest inclination to the pressure-based lumbar target.")
parser.add_argument("--stance-drive", action="store_true", help="Apply a backward virtual force at each loaded ankle using leg joint motors.")
parser.add_argument("--wave", action="store_true", help="Retarget the prompted wave using upper-arm direction and elbow bend plane.")
parser.add_argument("--standing-skill", choices=("stand","raise-right","raise-left","open-arms"), help="Run the same free-standing arm controller on a development target.")
parser.add_argument("--elevation-only", action="store_true", help="Use elevation and elbow flexion without shoulder twist for standing skills.")
parser.add_argument("--lateral-balance", action="store_true", help="Center the pelvis over the ankles using bilateral hip roll motors during the wave.")
parser.add_argument("--hip-gains", nargs=2, type=float, default=(300, 70), metavar=("KP", "KD"), help="Lateral hip feedback gains in Nm/m and Nm s/m.")
parser.add_argument("--load-weighted", action="store_true", help="Distribute lateral hip feedback by measured sole load.")
parser.add_argument("--whole-body-balance", action="store_true", help="Apply horizontal center-of-mass feedback through internal motors relative to the loaded soles.")
parser.add_argument("--standing-controller", action="store_true", help="Use ankle pitch and lateral whole-body feedback with identical gains for all five standing motions.")
parser.add_argument("--standing-target", type=Path, help="MotionGPT motion.npz for an independent standing-controller trial.")
parser.add_argument("--capture-hz", type=int, choices=(20, 50), default=20, help="Sample integrated states at this frequency, independently of the 20 Hz target.")
parser.add_argument("--lateral-stiffness", type=float, default=1000, help="Standing-controller lateral COM spring gain, N/m.")
parser.add_argument("--pelvis-upright", action="store_true", help="Stabilize pelvis orientation over the loaded foot frames with internal motor torques.")
parser.add_argument("--stance-feedforward", action="store_true", help="Predict gravity and moving-arm reaction at stance feet while retaining motor feedback.")
parser.add_argument("--standing-inverse-dynamics", action="store_true", help="Track the pose with a loaded-foot inverse dynamics controller.")
parser.add_argument("--ankle-moment", action="store_true", help="Distribute sagittal pendulum moment across loaded ankle motors.")
parser.add_argument("--fore-aft-balance", action="store_true", help="Enable the standing controller fore-aft center-of-mass feedback through loaded contacts.")
parser.add_argument("--preserve-heading", action="store_true", help="Rotate world arm targets with the horizontal chest heading.")
parser.add_argument("--pitch-only-compensation",action="store_true",help="Use only the world lateral-axis component of the chest rotation vector.")
parser.add_argument("--reach-aware-compensation", action="store_true",
                    help="Taper arm counter-rotation using the recorded clip's bilateral outward reach.")
parser.add_argument("--sole-section-compensation",action="store_true",help="Taper bilateral compensation when either shoe loads its heel or toe sections.")
parser.add_argument("--load-scaled-compensation",action="store_true",help="Scale chest counter-rotation by bilateral sole loading from the previous integration step.")
parser.add_argument("--torso-compensation",type=float,default=0.,help="Fraction of inverse chest rotation applied to standing arm commands.")
parser.add_argument("--world-arm-targets", action="store_true", help="Express standing arm orientations in the current chest frame each physics step.")
parser.add_argument("--mass-seed", type=int, help="Draw a fixed bilateral segment-share perturbation for this run.")
parser.add_argument("--mass-scale", type=float, default=1., help="Scale total physical mass independently of geometry and motor limits.")
parser.add_argument("--mass-profile", choices=("adult-mri","gymnast"), help="Apply a measured adult segment mass distribution after resizing the physical rig.")
parser.add_argument("--match-arm-lengths", action="store_true", help="Scale each generated arm segment to its physical rig length before fitting.")
parser.add_argument("--fit-arm-path", action="store_true", help="Fit elbow and wrist positions with a consecutive-pose regularizer.")
parser.add_argument("--arm-gravity", action="store_true", help="Add gravity compensation for arm motors using the current pose.")
parser.add_argument('--landing-com-ankles', action='store_true',
                    help='After swing-foot touchdown use whole-body fore-aft balance feedback at the ankles.')
parser.add_argument('--finish-transfer',action='store_true',
                    help='Allow eight more seconds for gated transfer and settle residual swing height after the reference ends.')
parser.add_argument('--planned-stance', action='store_true',
                    help='Shift toward the requested support shoe before following the source lift and descent.')
parser.add_argument('--com-ankles', action='store_true', help='Use fore-aft whole-body COM displacement and velocity for the standing ankle servos.')
parser.add_argument("--arm-velocity", nargs="?", const=1., default=0., type=float, metavar="FRACTION", help="Apply this fraction of target arm velocity through motor damping (default when enabled: 1).")
parser.add_argument("--arm-gain-scale",type=float,default=1.,help="Scale the shoulder and elbow position gains.")
parser.add_argument("--stiffer-arms", action="store_true", help="Double shoulder and elbow position gains for the arm tracking comparison.")
parser.add_argument("--lateral-damping", type=float, default=300, help="Standing-controller lateral COM damping, N s/m.")
parser.add_argument("--body-scale", type=float, default=1., help="Uniform linear scale of the Step 66 mannequin.")
parser.add_argument("--arm-ratio", type=float, default=1., help="Additional arm length and thickness scale relative to the torso.")
parser.add_argument("--arm-radius-ratio", type=float, help="Override arm capsule thickness independently of arm segment length (defaults to arm ratio).")
parser.add_argument("--size-aware-gains", action="store_true", help="Scale motor strength and balance feedback with body mass and length.")
for segment in ('thigh', 'shin', 'torso'):
    parser.add_argument(f'--{segment}-ratio', type=float, default=1., help=f'Additional {segment} length multiplier.')
parser.add_argument("--bend-cycle", action="store_true", help="Add one authored parallel-stance knee bend to the standing arm source.")
parser.add_argument('--trial-rig', type=Path, help='Alternative physical rig XML for a standing trial.')
parser.add_argument('--anticipate-landing', action='store_true',
                    help='Move the lateral target toward the ankle midpoint as the free foot descends.')
parser.add_argument('--bilateral-landing', action='store_true',
                    help='Use measured load on both shoes to control the lateral pressure center after touchdown.')
parser.add_argument('--landing-transfer', action='store_true',
                    help='Fade single-support pressure and stored lumbar lean as the source returns to center after touchdown.')
parser.add_argument('--swing-pitch', action='store_true',
                    help='Level swing shoe pitch during a pressure-controlled lift and observe six extra seconds for recovery.')
parser.add_argument('--stance-pressure', action='store_true',
                    help='Use stance ankle roll torque to track lateral ground pressure after the lift gate opens.')
parser.add_argument('--level-shoes', action='store_true',
                    help='Use a trial rig with bilateral ankle-roll motors to level the lateral shoe axes.')
parser.add_argument('--brake-transfer', action='store_true',
                    help='Reduce hip roll using the remaining lateral transfer distance and mass-center velocity.')
parser.add_argument('--hip-transfer', action='store_true',
                    help='Use bilateral hip roll to move the pelvis toward the stance ankle during transfer.')
parser.add_argument('--center-over-shoe', action='store_true',
                    help='Steer the mass center toward the stance ankle and check loaded contact bounds and speed before lift.')
parser.add_argument('--load-gated-lift', choices=['left','right'],
                    help='Wait for sustained double-support transfer to the named stance side before following opposite ankle lift.')
parser.add_argument('--fixed-shift-origin', action='store_true',
                    help='Reference lateral weight transfer to the initial ankle midpoint without added lumbar tilt.')
parser.add_argument('--track-weight-shift', action='store_true',
                    help='Track generated lateral pelvis travel relative to the ankle midpoint.')
parser.add_argument('--ankle-feedback-scale', type=float, default=1.,
                    help='Multiplier on the standing controller ankle correction for sagittal drift.')
parser.add_argument('--reach-aware-ankles',action='store_true',
                    help='Schedule sagittal balance gain from simultaneous outward wrist excursion in the source clip.')
parser.add_argument("--leg-velocity", action="store_true",
                    help="Add the Kimodo hip and knee reference velocities to motor damping feedback.")
parser.add_argument("--swing-foot", action="store_true",
                    help="Track the unloaded ankle in forward and vertical directions with internal leg motors.")
parser.add_argument("--audit-floor-loads", type=Path, metavar="NPZ",
                    help="Save solver floor loads at every integration step and sampled poses to a separate audit file.")
parser.add_argument('--arm-preview-ms',type=int,default=0,help='Preview a prerecorded standing arm target, ramping in from the original initial pose.')
parser.add_argument("--print-report-path", action="store_true", help="Print the saved report path after a successful trial.")
parser.add_argument("--head-calibration",type=Path,help="Drive neck swing from HumanML landmarks using a standing calibration JSON.")
parser.add_argument("--chest-tracking",type=float,default=0.,help="Fraction of the source world chest orientation requested at the thoracic joint.")
parser.add_argument("--source-timed-lift",action="store_true",help="Prepare weight transfer before the first sustained source lift and follow its original clock after support is verified.")
parser.add_argument("--transfer-gain", type=float, help="Lateral hip feedback gain on predicted center error during a source-timed preparation.")
parser.add_argument("--pressure-transfer",action="store_true",help="Use load-weighted ankle roll feedback during approach to single support.")
parser.add_argument("--stance-load-gate", action="store_true",help="Allow verified stance support when the free sole has already unloaded.")
parser.add_argument("--swing-path",type=float,default=0.,help="Blend the fitted swing hip and knee trajectory into a supported lift.")
parser.add_argument("--support-lead",type=float,default=.65,help="Finish the planned transfer ramp this many seconds before the source 3 cm lift.")
parser.add_argument("--sole-pressure-integral",type=float,default=0.,help="Single-support roll pressure integral gain per second.")
parser.add_argument("--pelvis-fore-aft",action="store_true",help="Track the source pelvis fore-aft with the ankle and loaded leg motors.")
args=parser.parse_args()
if args.pelvis_fore_aft and not (args.swing_path and args.landing_com_ankles):
    parser.error("--pelvis-fore-aft requires a fitted swing path and COM ankle control")
if not np.isfinite(args.sole_pressure_integral) or args.sole_pressure_integral<0 or (args.sole_pressure_integral and not args.stance_pressure):
    parser.error("A positive sole pressure integral gain requires stance pressure feedback")
if not np.isfinite(args.support_lead) or args.support_lead<0 or (args.support_lead!=.65 and not args.source_timed_lift):
    parser.error("--support-lead requires a nonnegative lead and a source-timed lift")
if not 0<=args.swing_path<=1 or (args.swing_path and not args.source_timed_lift):
    parser.error("--swing-path needs a blend between zero and one and a source-timed lift")
if args.stance_load_gate and not args.source_timed_lift:
    parser.error("--stance-load-gate requires a source-timed lift")
if args.pressure_transfer and not args.source_timed_lift:
    parser.error("--pressure-transfer requires a source-timed lift")
if args.transfer_gain is not None and (not args.source_timed_lift or not 0 < args.transfer_gain <= 12):
    parser.error("--transfer-gain requires a source-timed lift and a gain in (0, 12]")
if args.source_timed_lift and not (args.planned_stance and args.brake_transfer and args.finish_transfer):
    parser.error("--source-timed-lift requires planned stance, braked hip transfer and landing recovery")
if not 0 <= args.chest_tracking <= 1 or (args.chest_tracking and not args.head_calibration):
    parser.error("--chest-tracking needs --head-calibration and a fraction between zero and one")
if args.head_calibration and not args.standing_target:
    parser.error("--head-calibration requires --standing-target")
if (args.mass_seed is not None or args.mass_scale != 1.) and not args.mass_profile:
    parser.error("Mass variation requires a named mass profile")
if not np.isfinite(args.mass_scale) or args.mass_scale <= 0 or (args.mass_seed is not None and args.mass_seed < 0):
    parser.error("Use positive finite total mass scale and a nonnegative seed")
if args.arm_preview_ms<0 or (args.arm_preview_ms and not args.standing_controller):
    parser.error('Arm preview requires a nonnegative duration and the standing controller.')
if not 0 <= args.arm_velocity <= 1:
    parser.error("--arm-velocity must be between zero and one")
if not np.isfinite(args.arm_gain_scale) or args.arm_gain_scale<=0 or (args.stiffer_arms and args.arm_gain_scale!=1):
    parser.error("Choose a positive arm gain scale or --stiffer-arms")
arm_gain_scale=2. if args.stiffer_arms else args.arm_gain_scale
if args.quadratic_lean_taper and not args.reach_aware_lean:
    parser.error("--quadratic-lean-taper requires reach-aware lean")
if args.reach_aware_lean:
    if not args.reach_aware_ankles or args.forward_balance_lean or args.track_weight_shift or args.source_lean:
        parser.error("--reach-aware-lean requires reach-aware ankles and a free lumbar target")
    args.support_lean = True
if args.forward_balance_lean:
    if not args.standing_controller or args.source_lean or args.track_weight_shift:
        parser.error("--forward-balance-lean requires a standing controller with a free lumbar target")
    args.support_lean = True
if args.swing_foot and not (args.kimodo_walk_turn and args.stance_drive and not args.leg_velocity):
    parser.error("--swing-foot requires the walk-and-turn stance-drive baseline")
if args.kimodo_walk_turn:
    args.kimodo=True
if args.leg_velocity and not args.kimodo:
    parser.error("--leg-velocity requires a Kimodo reference")
if args.reach_aware_ankles and (not args.standing_controller or args.ankle_feedback_scale!=1):
    parser.error('--reach-aware-ankles requires the standing controller and automatic gain selection')
if not np.isfinite(args.ankle_feedback_scale) or args.ankle_feedback_scale<=0 or (args.ankle_feedback_scale!=1 and not args.standing_controller):
    parser.error('Custom ankle feedback requires a positive finite multiplier and the standing controller')
if args.finish_transfer and not args.planned_stance:
    parser.error('--finish-transfer requires the planned stance controller')
if args.planned_stance and not args.anticipate_landing:
    parser.error('--planned-stance requires the anticipatory landing controller')
if args.landing_com_ankles and not args.landing_transfer:
    parser.error('--landing-com-ankles requires touchdown detection')
if args.anticipate_landing and not args.bilateral_landing:
    parser.error('--anticipate-landing requires --bilateral-landing')
if args.bilateral_landing and not args.landing_transfer:
    parser.error('--bilateral-landing requires --landing-transfer')
if args.landing_transfer and not args.swing_pitch:
    parser.error('--landing-transfer requires a pressure-controlled swing-pitch trial')
if args.swing_pitch and not args.stance_pressure:
    parser.error('--swing-pitch requires --stance-pressure')
if args.stance_pressure and not args.level_shoes:
    parser.error('--stance-pressure requires an actuated roll ankle')
if args.level_shoes and not (args.center_over_shoe and args.trial_rig):
    parser.error('--level-shoes requires a center-over-shoe trial with a roll-capable ankle rig')
if args.brake_transfer and not args.hip_transfer:
    parser.error('--brake-transfer requires --hip-transfer')
if args.hip_transfer and not args.center_over_shoe:
    parser.error('--hip-transfer requires --center-over-shoe')
if args.center_over_shoe and not args.load_gated_lift:
    parser.error('--center-over-shoe requires --load-gated-lift')
if args.load_gated_lift and (not args.track_weight_shift or args.lateral or args.fixed_shift_origin):
    parser.error('--load-gated-lift uses weight transfer and neutral stance leg targets')
if args.fixed_shift_origin and not args.track_weight_shift:
    parser.error('--fixed-shift-origin requires --track-weight-shift')
if args.track_weight_shift and (not args.standing_controller or args.bend_cycle or args.kimodo):
    parser.error('--track-weight-shift requires a MotionGPT standing-controller trial without a bend cycle')
if args.bend_cycle and not args.standing_controller:
    parser.error("--bend-cycle requires --standing-controller")
proportions = (args.thigh_ratio, args.shin_ratio, args.torso_ratio)
radius_ratio = args.arm_ratio if args.arm_radius_ratio is None else args.arm_radius_ratio
if not all(np.isfinite(v) and v > 0 for v in (args.body_scale, args.arm_ratio, radius_ratio, *proportions)):
    parser.error("Body and segment scales must be finite and positive")
resized = (args.body_scale, args.arm_ratio, radius_ratio) != (1., 1., 1.) or proportions != (1., 1., 1.)
if args.size_aware_gains and not resized:
    parser.error("--size-aware-gains requires a resized mannequin")
if resized and not (args.standing_controller or args.kimodo):
    parser.error("Body-size trials require --standing-controller or --kimodo")
if args.lateral_damping != 300 and (not args.standing_controller or not np.isfinite(args.lateral_damping) or args.lateral_damping < 0):
    parser.error("Nonnegative custom lateral damping requires --standing-controller")
if args.lateral_stiffness != 1000 and (not args.standing_controller or not np.isfinite(args.lateral_stiffness) or args.lateral_stiffness <= 0):
    parser.error("A positive lateral stiffness requires --standing-controller")
if args.standing_target and (not args.standing_controller or args.kimodo):
    parser.error("--standing-target requires the MotionGPT standing controller")
if args.com_ankles and not args.standing_controller:
    parser.error('--com-ankles requires the standing controller')
if args.standing_controller:
    args.wave = args.whole_body_balance = True
if args.whole_body_balance:
    if not args.wave:
        parser.error("--whole-body-balance requires --wave")
    args.ankle_balance = True
if args.load_weighted:
    args.lateral_balance = True
if args.lateral_balance:
    if not args.wave:
        parser.error("--lateral-balance requires --wave")
    args.ankle_balance = True
if args.elevation_only and not args.standing_skill:
    parser.error("--elevation-only requires --standing-skill")
if args.standing_skill:
    args.wave = True
if args.wave:
    args.elbows = True
if args.stance_drive:
    args.source_lean = True
if args.source_lean:
    args.pelvis_feedback = True
if args.start_in_pose and not args.kimodo:
    parser.error("--start-in-pose requires --kimodo")
if args.pelvis_feedback:
    args.support_lean = True
if args.support_lean:
    args.ankle_balance = True
if args.ankle_balance and not (args.kimodo or args.wave):
    parser.error("--ankle-balance requires --kimodo, --wave or --standing-skill")
if args.moving_ankle_reference and not (args.kimodo and args.ankle_balance):
    parser.error('--moving-ankle-reference requires a Kimodo ankle-balance trial')
if args.initial_forward_speed and not args.kimodo:
    parser.error("--initial-forward-speed requires --kimodo")
if args.kimodo:
    args.lateral = args.elbows = args.hip_pitch = True
if args.hip_pitch and not args.lateral:
    parser.error("--hip-pitch requires --lateral")
folder=Path(__file__).resolve().parent
root=folder.parents[1]
sys.path.insert(0,str(root/'tools/mujoco_step36'))
from posture_control import GAINS

source=folder/('lateral-01' if args.lateral else 'second-clip')/'motion.npz'
if args.wave:
    source = (folder/'standing-set'/args.standing_skill if args.standing_skill else folder/'right-wave')/'motion.npz'
if args.standing_target:
    source = args.standing_target.resolve()
xml=root/'data/mujoco_step66/actuated_model.xml'
if args.trial_rig:
    if not args.standing_controller:
        parser.error('--trial-rig requires a standing trial')
    xml=args.trial_rig.resolve()
if args.match_arm_lengths and not (args.fit_arm_path and args.standing_controller):
    parser.error("--match-arm-lengths requires --fit-arm-path and --standing-controller")
source_hz = 20
if args.kimodo:
    source = folder.parent/'evidence/page6/run-leap/motion.npz'
    skeleton_file=source.with_name('skeleton.json')
    if args.kimodo_walk_turn:
        source=folder.parent/'evidence/kimodo/walk-turn/motion.npz'
    soma = np.load(source)['posed_joints']
    names_soma = json.loads(skeleton_file.read_text())['names']
    mapped = ['Hips','LeftLeg','RightLeg','Spine1','LeftShin','RightShin','Spine2',
              'LeftFoot','RightFoot','Chest','LeftToeBase','RightToeBase','Neck1','LeftShoulder',
              'RightShoulder','Head','LeftArm','RightArm','LeftForeArm','RightForeArm','LeftHand','RightHand']
    native = soma[:, [names_soma.index(name) for name in mapped]]
    t = np.arange(0,len(native),1.5)
    lo = t.astype(int)
    alpha = (t - lo)[:, None, None]
    p = native[lo] * (1-alpha) + native[np.minimum(lo+1,len(native)-1)] * alpha
else:
    with np.load(source) as reference:
        p = reference['positions_y_up']
        if args.standing_target and 'source_hz' in reference:
            source_hz = float(reference['source_hz'].item())
            if not np.isfinite(source_hz) or source_hz <= 0:
                raise ValueError('Expected a positive finite standing reference rate')
model=mj.MjModel.from_xml_path(str(xml))
if resized:
    from body_size import scaled_rig
    import xml.etree.ElementTree as ET
    base_mass = model.body_mass.sum()
    tree = scaled_rig(xml, args.body_scale, args.arm_ratio, *proportions, arm_radius_ratio=radius_ratio)
    # Use the original mannequin's effective density, including its compiler mass adjustment.
    mass_template = scaled_rig(xml, 1., 1.)
    native_mass = mj.MjModel.from_xml_string(ET.tostring(mass_template.getroot(), encoding="unicode")).body_mass.sum()
    density = float(tree.find("default/geom").get("density"))
    tree.find("default/geom").set("density", str(density * base_mass / native_mass))
    if args.size_aware_gains:
        mass_ratio = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode")).body_mass.sum() / base_mass
        torque_ratio = mass_ratio * args.body_scale
        for actuator in tree.findall("actuator/general"):
            limits = np.fromstring(actuator.get("forcerange"), sep=" ") * torque_ratio
            bias = np.fromstring(actuator.get("biasprm"), sep=" ")
            bias[2] *= torque_ratio * np.sqrt(args.body_scale)
            actuator.set("forcerange", " ".join(map(str, limits)))
            actuator.set("biasprm", " ".join(map(str, bias)))
    resized_xml = ET.tostring(tree.getroot(), encoding="utf-8")
    model = mj.MjModel.from_xml_string(resized_xml.decode())
if args.mass_profile:
    import xml.etree.ElementTree as ET
    from segment_mass_profile import apply_profile
    physical = ET.fromstring(resized_xml) if resized else ET.parse(xml).getroot()
    mass_record = apply_profile(ET.ElementTree(physical),args.mass_profile,model.body_mass.sum(),
                                seed=args.mass_seed,mass_scale=args.mass_scale)
    resized_xml = ET.tostring(physical,encoding="utf-8")
    model = mj.MjModel.from_xml_string(resized_xml.decode())
data=mj.MjData(model)
if args.initial_forward_speed:
    initial_speed = float((native[1,0,2] - native[0,0,2]) * 30)
    data.qvel[1] = initial_speed
mj.mj_forward(model,data)
# Project generated elevation relative to the horizontal onto the rig's frontal plane.
target=model.qpos0.copy()
goals=[]
hinge_goals={}
names=['pelvis','left_hip','right_hip','lumbar','left_knee','right_knee','thoracic',
       'left_ankle','right_ankle','chest','left_toe','right_toe','neck','left_shoulder',
       'right_shoulder','head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
ids=[model.body('body_'+n).id for n in names]
for side,s,e,sign in [('left',16,18,1),('right',17,19,-1)]:
    v=p[:,e]-p[:,s]
    elevation=np.arctan2(v[:,1],np.linalg.norm(v[:,[0,2]],axis=1))
    rest=data.xpos[ids[e]]-data.xpos[ids[s]]
    rest_angle=np.arctan2(rest[2],np.linalg.norm(rest[:2]))
    goals.append(sign*(elevation-rest_angle))
    if args.elbows:
        forearm=p[:,e+2]-p[:,e]
        cosine=np.sum(v*forearm,axis=1)/(np.linalg.norm(v,axis=1)*np.linalg.norm(forearm,axis=1))
        joint=model.joint('joint_'+side+'_elbow')
        hinge_goals[int(joint.qposadr[0])]=np.clip(np.arccos(np.clip(cosine,-1,1)),*joint.range)
if args.wave and not args.elevation_only:
    from scipy.spatial.transform import Rotation, Slerp
    def basis(first, second):
        first = first / np.linalg.norm(first)
        normal = np.cross(first, second)
        normal /= np.linalg.norm(normal)
        return np.column_stack((first, np.cross(normal, first), normal))
    lateral_axis = p[0,2] - p[0,1]
    lateral_axis[1] = 0
    lateral_axis /= np.linalg.norm(lateral_axis)
    up_axis = np.array([0.,1.,0.])
    transform = np.stack((lateral_axis, np.cross(up_axis,lateral_axis), up_axis))
    wave_targets = {}
    for side, shoulder in [('left',16),('right',17)]:
        elbow = shoulder + 2
        upper = data.xpos[ids[elbow]]-data.xpos[ids[shoulder]]
        lower = data.xpos[ids[elbow+2]]-data.xpos[ids[elbow]]
        hinge = model.joint('joint_'+side+'_elbow')
        address = int(model.joint('joint_'+side+'_shoulder').qposadr[0])
        matrices = []
        for i, angle in enumerate(hinge_goals[int(hinge.qposadr[0])]):
            bent = Rotation.from_rotvec(hinge.axis*max(.01,angle)).apply(lower)
            desired = basis(transform@(p[i,elbow]-p[i,shoulder]),transform@(p[i,elbow+2]-p[i,elbow]))
            matrices.append(desired @ basis(upper,bent).T)
        if args.fit_arm_path:
            from scipy.optimize import least_squares
            elbow_angles = hinge_goals[int(hinge.qposadr[0])]
            shoulder_limit = model.joint('joint_'+side+'_shoulder').range[1]
            previous = np.r_[Rotation.from_matrix(matrices[0]).as_rotvec(), elbow_angles[0]]
            for i in range(len(p)):
                reference = (p[i,[elbow,elbow+2]] - p[i,shoulder]) @ transform.T
                if resized or args.match_arm_lengths:
                    segments = np.stack((reference[0], reference[1] - reference[0]))
                    lengths = np.linalg.norm([upper, lower], axis=1)
                    reference = np.cumsum(segments * (lengths / np.linalg.norm(segments, axis=1))[:, None], axis=0)
                def residual(v):
                    rot = Rotation.from_rotvec(v[:3])
                    forearm = Rotation.from_rotvec(hinge.axis*v[3]).apply(lower)
                    positions = rot.apply([upper, upper + forearm])
                    return np.r_[(positions-reference).ravel(), 0.04*(v-previous),
                                 10*max(0.,np.linalg.norm(v[:3])-shoulder_limit)]
                fit = least_squares(residual, previous,
                                    bounds=([-np.inf]*3+[hinge.range[0]], [np.inf]*3+[hinge.range[1]]))
                previous = fit.x
                matrices[i] = Rotation.from_rotvec(previous[:3]).as_matrix()
                elbow_angles[i] = previous[3]
        wave_targets[address] = Slerp(np.arange(len(p))/source_hz,Rotation.from_matrix(matrices))
hip_goals = {}
pitch_goals = {}
if args.lateral:
    lateral = p[0, 2] - p[0, 1]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    for side, hip in [('left', 1), ('right', 2)]:
        thigh = p[:, hip + 3] - p[:, hip]
        shin = p[:, hip + 6] - p[:, hip + 3]
        hip_address = int(model.joint('joint_' + side + '_hip').qposadr[0])
        hip_goals[hip_address] = np.arctan2(-(thigh @ lateral), -thigh[:, 1])
        if args.hip_pitch:
            forward = np.cross([0., 1., 0.], lateral)
            # Orient forward toward the toes in the source rest frame.
            if np.dot(forward, p[0, 10] - p[0, 7]) < 0:
                forward *= -1
            pitch_goals[hip_address] = np.arctan2(thigh @ forward, np.hypot(thigh @ lateral, thigh[:, 1]))
        cosine = (thigh * shin).sum(axis=1) / (np.linalg.norm(thigh, axis=1) * np.linalg.norm(shin, axis=1))
        knee = model.joint('joint_' + side + '_knee')
        hinge_goals[int(knee.qposadr[0])] = np.clip(np.arccos(np.clip(cosine, -1, 1)), *knee.range)
channels=[]
velocity_damping = np.zeros(model.nu)
for i in range(model.nu):
    name=model.actuator(i).name.removeprefix('torque_')
    joint,axis=name.rsplit('_',1)
    jid=model.joint('joint_'+joint).id
    kind = joint.split('_')[-1]
    if ((kind in ("shoulder", "elbow") and args.arm_velocity) or
        (kind in ("hip", "knee") and args.leg_velocity)):
        velocity_damping[i] = -model.actuator_biasprm[i, 2]
        if kind in ("shoulder", "elbow"):
            velocity_damping[i] *= args.arm_velocity
    gain = GAINS[kind][0]
    if kind in ('shoulder', 'elbow'):
        gain *= arm_gain_scale
    if args.size_aware_gains:
        gain *= torque_ratio
    channels.append((int(model.jnt_dofadr[jid])+int(axis), gain))
dofs,gains=np.array(channels).T
dofs=dofs.astype(int)
assert np.min(dofs)>=6
qerr=np.zeros(model.nv)
if args.arm_gravity:
    gravity_data = mj.MjData(model)
    arm_motors = [i for i in range(model.nu) if any(k in model.actuator(i).name for k in ("shoulder", "elbow"))]
load_fraction = 0.
fraction_samples = []
body_weight = model.body_mass.sum()*np.linalg.norm(model.opt.gravity)
previous_target = target.copy()
target_velocity = np.zeros(model.nv)
times=np.arange(len(p))/source_hz
if args.head_calibration:
    from world_reference import reference as rig_reference, calibrated_head, chest_axes
    from scipy.spatial.transform import Rotation, Slerp
    calibration_bytes = args.head_calibration.read_bytes()
    neutral_ray = json.loads(calibration_bytes)["neutral_ray"]
    _, source_positions = rig_reference(model, p, source_hz)
    head_segment = calibrated_head(model, source_positions, neutral_ray) - source_positions[:,12]
    desired = np.einsum("tji,tj->ti", chest_axes(source_positions), head_segment)
    desired /= np.linalg.norm(desired, axis=1, keepdims=True)
    rest_ray = model.body("body_head").pos.copy()
    rest_ray /= np.linalg.norm(rest_ray)
    neck = model.joint("joint_neck")
    neck_address = neck.qposadr[0]
    # Shortest swing about an axis perpendicular to the observed direction.
    cosine = np.clip(desired @ rest_ray,-1,1)
    if np.any(np.arccos(cosine) > neck.range[1]+1e-8):
        raise ValueError("Calibrated head direction exceeds neck joint range")
    quat = np.column_stack([1+cosine,np.cross(rest_ray,desired)])
    neck_motion = Slerp(times,Rotation.from_quat(quat,scalar_first=True))
    if args.chest_tracking:
        chest_motion = Slerp(times,Rotation.from_matrix(chest_axes(source_positions)))
        thoracic = model.joint("joint_thoracic")
        thoracic_address = thoracic.qposadr[0]
        parent_id = model.body_parentid[model.body("body_thoracic").id]
        chest_limit_ticks = 0
real=[]; torque=[]; contact=[]; errors=[]; targets=[]; realized_qpos=[]
floor_id = model.geom('floor').id
sole_side = {i: side for side, name in enumerate(('left', 'right'))
             for i in range(model.ngeom) if model.geom(i).name.startswith('sole_' + name + '_')}
if args.sole_section_compensation:
    section_index={g:int(model.geom(g).name.rsplit('_',1)[1]) for g in sole_side}
    for foot in (0,1):
        assert sorted(section_index[g] for g in sole_side if sole_side[g]==foot)==list(range(6))
ground_loads = []
surface_loads = []
support_samples = []
ankles = [model.joint('joint_'+side+'_ankle') for side in ('left', 'right')]
if args.source_lean:
    torso = p[:,9] - p[:,0]
    source_lean = np.arctan2(torso[:,2], torso[:,1])
if args.stance_drive or args.moving_ankle_reference:
    target_speed = np.gradient(p[:,0,2], times)
if args.stance_drive:
    jacobian = np.zeros((3, model.nv))
if args.swing_foot:
    swing_legs = []
    for index, side in enumerate(("left", "right")):
        hip, knee, ankle = (ids[i + index] for i in (1, 4, 7))
        offset = np.zeros((len(p), 2))
        for source_start, child in ((1, knee), (4, ankle)):
            segment = p[:, source_start + index + 3] - p[:, source_start + index]
            unit = segment / np.linalg.norm(segment, axis=1, keepdims=True)
            offset += unit[:, [2, 1]] * np.linalg.norm(model.body_pos[child])
        motors = np.array([i for i in range(model.nu) if model.actuator(i).name.startswith(
            (f"torque_{side}_hip_", f"torque_{side}_knee_"))])
        swing_legs.append((hip, ankle, motors, offset, np.gradient(offset, times, axis=0)))
    hip_jac = np.zeros_like(jacobian)
if args.whole_body_balance:
    com_jac = np.zeros((3, model.nv))
    contact_jac = np.zeros_like(com_jac)
    supported_jac = np.zeros_like(com_jac)
    balance_peak = np.zeros(model.nu)
    stance_center = data.xpos[[ids[7], ids[8]], :2].mean(axis=0)
capture_stride = round(1 / (args.capture_hz * model.opt.timestep))
if args.fore_aft_balance and not args.standing_controller:
    parser.error("--fore-aft-balance requires --standing-controller")
if args.reach_aware_compensation and not (args.reach_aware_ankles and args.torso_compensation):
    parser.error("Reach-aware compensation requires reach-aware ankles and torso compensation.")
if args.sole_section_compensation and not args.load_scaled_compensation:
    parser.error('Sole section compensation requires load-scaled compensation.')
if args.load_scaled_compensation and not args.torso_compensation:
    parser.error("Load-scaled compensation requires a nonzero torso compensation fraction")
if args.pitch_only_compensation and not args.torso_compensation:
    parser.error('Pitch-only compensation requires a nonzero compensation fraction')
if not 0<=args.torso_compensation<=1 or (args.torso_compensation and
        (args.world_arm_targets or not args.standing_controller or args.elevation_only)):
    parser.error("Use torso compensation from zero to one with full standing arm targets")
if args.preserve_heading and not args.world_arm_targets:
    parser.error("--preserve-heading requires --world-arm-targets")
if args.world_arm_targets and (not args.standing_controller or args.elevation_only):
    parser.error("--world-arm-targets requires full standing-controller arm trajectories")
if args.bend_cycle:
    leg_addresses = [tuple(int(model.joint(f'joint_{side}_{part}').qposadr[0]) for part in ('hip', 'knee'))
                     for side in ('left', 'right')]
if args.track_weight_shift:
    source_axis = p[0,2] - p[0,1]
    source_axis[1] = 0
    source_axis /= np.linalg.norm(source_axis)
    lateral_path = (p[:,0] - p[:,[7,8]].mean(axis=1)) @ source_axis
    lateral_path -= lateral_path[0]
    lumbar = model.joint('joint_lumbar')
    lumbar_address = int(lumbar.qposadr[0])
    initial_ankle_midpoint = data.xpos[ids[7:9], 0].mean()
    stance_half_width = abs(data.xpos[ids[7],0]-data.xpos[ids[8],0])/2
if args.load_gated_lift:
    stance_side = int(args.load_gated_lift == 'right')
    free_side = 1 - stance_side
    free_name = ('left', 'right')[free_side]
    swing_hip = int(model.joint(f'joint_{free_name}_hip').qposadr[0])
    swing_knee = int(model.joint(f'joint_{free_name}_knee').qposadr[0])
    source_leg = sum(np.linalg.norm(p[:,j+free_side]-p[:,j+3+free_side],axis=1)
                     for j in (1,4))
    rise = p[:,7+free_side,1]-p[0,7+free_side,1]
    lift_fraction = np.clip(rise / source_leg, 0, .4)
    lift_frames = np.flatnonzero(lift_fraction > .001)
    if not len(lift_frames):
        parser.error('The specified swing ankle has no upward excursion')
    lift_onset = times[np.flatnonzero(lift_fraction[:lift_frames[0]+1] < 1e-8)[-1]]
    if args.source_timed_lift:
        # Use both distal markers so toe pitching or an isolated noisy frame cannot start the cue.
        foot_rise = (p[:,[7+free_side,10+free_side],1]-p[0,[7+free_side,10+free_side],1]).min(axis=1)
        n = max(2,round(.20*source_hz))
        sustained = np.convolve((foot_rise>=.03).astype(int),np.ones(n,dtype=int),mode="valid")
        starts = np.flatnonzero(sustained == n)
        if not len(starts):
            parser.error("The source has no sustained 3 cm lift")
        lift_cue = times[starts[0]]
        transfer_duration = max(.35,lift_cue-args.support_lead)
    if args.swing_path:
        from scipy.spatial.transform import Rotation, Slerp
        from whole_pose_trial import fit
        from world_reference import BODIES,reference as leg_reference
        _, leg_points = leg_reference(model,p,source_hz)
        if args.pelvis_fore_aft:
            pelvis_to_com_y = data.subtree_com[ids[0],1]-data.xpos[ids[0],1]
            neutral_com_y = data.subtree_com[ids[0],1]
        body_ids = [model.body("body_"+name).id for name in BODIES]
        fit_keys = fit(model,body_ids,leg_points,False,False,False)
        hip_keys = Rotation.from_quat(fit_keys[:,3:7],scalar_first=True)*Rotation.from_quat(
            fit_keys[:,swing_hip:swing_hip+4],scalar_first=True)
        hip_path = Slerp(times,hip_keys)
        knee_path = fit_keys[:,swing_knee]
        hip_limit = model.joint("joint_"+free_name+"_hip").range[1]
        swing_limited_ticks = 0
    load_since = lift_started = None
    transfer_clock = 0.
    if args.center_over_shoe:
        if args.hip_transfer:
            transfer_hips = [int(model.joint('joint_'+side+'_hip').qposadr[0]) for side in ('left','right')]
            leg_height = abs(data.xpos[ids[1],2] - data.xpos[ids[7],2])
        if args.level_shoes:
            roll_ankles = [model.joint(f'joint_{side}_roll_ankle') for side in ('left','right')]
        if args.stance_pressure:
            pressure_motor = model.actuator(f'torque_{args.load_gated_lift}_roll_ankle_0').id
            pressure_trace = []
            pressure_bias = 0.
            if args.bilateral_landing:
                landing_motors = [model.actuator(f'torque_{s}_roll_ankle_0').id for s in ('left','right')]
                landing_trace = []
                anticipated_s = None
                peak_lift = lift_fraction.max()
                peak_time = times[np.argmax(lift_fraction)]
            landing_time = None
        center_samples = []
        lean_integral = 0.
        previous_center = data.subtree_com[ids[0],0]
        source_transfer = np.max(np.abs(lateral_path))
        if source_transfer < 1e-6 and not args.planned_stance:
            parser.error('The source has no lateral transfer')

ankle_multiplier = args.ankle_feedback_scale
if args.reach_aware_ankles:
    axis = p[0,2] - p[0,1]
    axis[1] = 0
    axis /= np.linalg.norm(axis)
    reach = (p[:,20:22]-p[:,16:18]) @ axis * [-1,1]
    arm_lengths = sum(np.linalg.norm(p[:,i+2:i+4]-p[:,i:i+2],axis=-1).mean(0) for i in (16,18))
    bilateral_gain = float(((reach-reach[0])/arm_lengths).min(axis=1).max())
    bilateral_blend = float(np.clip((bilateral_gain-.1)/.3,0,1))
    ankle_multiplier = 1 - .6*bilateral_blend
    lumbar_fraction = 1 - (bilateral_blend**2 if args.quadratic_lean_taper else bilateral_blend)
capture_times = []
steps=round(len(native)/30/model.opt.timestep) if args.kimodo else round(len(p)/source_hz/model.opt.timestep)
if args.finish_transfer:
    steps += round(8 / model.opt.timestep)
if args.swing_pitch:
    steps += round(6 / model.opt.timestep)
if args.audit_floor_loads:
    integrated_loads = np.zeros((steps,3))
    audit_wrench = np.zeros(6)
    audit_jacobian = np.zeros((3,model.nv))
    speed_times_load = np.zeros((steps,2))
    deepest_contact = np.zeros((steps,2))
    sole_clearance = np.empty((steps, 2))
    sole_geoms = [[geom for geom, side in sole_side.items() if side == foot] for foot in (0, 1)]
if args.stance_feedforward and (not args.arm_gravity or args.standing_inverse_dynamics):
    parser.error("--stance-feedforward requires arm gravity and the standing motor servos")
if args.mass_profile:
    step_loads = np.zeros((steps,3))
    step_wrench = np.zeros(6)
if args.standing_inverse_dynamics or args.stance_feedforward:
    if not (args.standing_controller and args.arm_velocity):
        parser.error("--standing-inverse-dynamics requires standing control and arm velocity targets")
    from standing_inverse_dynamics import StandingInverseDynamics
    inverse_controller = StandingInverseDynamics(model,data,ids[7:9],dofs)
if args.pelvis_upright:
    if not args.standing_controller:
        parser.error("--pelvis-upright requires the standing controller")
    rotational_jac = np.zeros((3,model.nv))
    foot_rotation = np.zeros_like(rotational_jac)
    initial_orientation = Rotation.from_matrix(data.xmat[ids[0]].reshape(3,3))
if args.ankle_moment:
    if not args.standing_controller:
        parser.error("--ankle-moment requires a standing controller")
    ankle_motors = [model.actuator("torque_"+side+"_ankle_0").id for side in ("left","right")]
    rest_com_offset = data.subtree_com[ids[0],1] - data.xpos[[ids[7],ids[8]],1].mean()
if args.com_ankles or args.landing_com_ankles:
    neutral_offset = data.subtree_com[ids[0],1] - data.xpos[[ids[7],ids[8]],1].mean()
elbow_addresses={int(model.joint("joint_"+side+"_elbow").qposadr[0]) for side in ("left","right")}
for step in range(steps):
    arm_time=data.time+min(data.time,args.arm_preview_ms/1000)
    for side,angles in zip(('left','right'),goals):
        theta=np.interp(arm_time,times,angles)
        addr=model.jnt_qposadr[model.joint('joint_'+side+'_shoulder').id]
        target[addr:addr+4]=[np.cos(theta/2),0,np.sin(theta/2),0]
    for address, angles in hip_goals.items():
        half_angle = np.interp(data.time, times, angles) / 2
        target[address:address + 4] = [np.cos(half_angle), 0, np.sin(half_angle), 0]
        if address in pitch_goals:
            pitch = np.interp(data.time, times, pitch_goals[address]) / 2
            roll_quat = target[address:address + 4].copy()
            mj.mju_mulQuat(target[address:address + 4], roll_quat, np.array([np.cos(pitch), np.sin(pitch), 0., 0.]))
    for address,bends in hinge_goals.items():
        target[address]=np.interp(arm_time if address in elbow_addresses else data.time,times,bends)
    if args.wave and not args.elevation_only:
        if args.torso_compensation:
            chest=Rotation.from_quat(data.xquat[ids[9]],scalar_first=True)
            correction_axis=chest.as_rotvec()
            if args.pitch_only_compensation: correction_axis[1:]=0
            fraction=args.torso_compensation*(load_fraction if args.load_scaled_compensation else 1.)
            if args.reach_aware_compensation:
                fraction *= 1 - bilateral_blend
            counter_rotation=Rotation.from_rotvec(-fraction*correction_axis)
        for address, interp in wave_targets.items():
            orientation = interp(min(arm_time,times[-1]))
            if args.torso_compensation:
                orientation=counter_rotation*orientation
            if args.world_arm_targets:
                chest = Rotation.from_quat(data.xquat[ids[9]], scalar_first=True)
                if args.preserve_heading:
                    lateral = chest.as_matrix()[:, 0]
                    yaw = np.arctan2(lateral[1], lateral[0])
                    orientation = Rotation.from_rotvec([0, 0, yaw]) * orientation
                orientation = chest.inv() * orientation
            target[address:address+4] = orientation.as_quat(scalar_first=True)
        if step == 0:
            data.qpos[7:] = target[7:]
            mj.mj_forward(model,data)
    if args.head_calibration:
        target[neck_address:neck_address+4] = neck_motion(min(data.time,times[-1])).as_quat(scalar_first=True)
        if args.chest_tracking:
            parent_rotation = Rotation.from_quat(data.xquat[parent_id],scalar_first=True)
            desired_rotation = parent_rotation.inv()*chest_motion(min(data.time,times[-1]))
            swing = args.chest_tracking * desired_rotation.as_rotvec()
            magnitude = np.linalg.norm(swing)
            if magnitude > thoracic.range[1]:
                swing *= thoracic.range[1]/magnitude
                chest_limit_ticks += 1
            target[thoracic_address:thoracic_address+4] = Rotation.from_rotvec(swing).as_quat(scalar_first=True)
        if step == 0:
            if args.chest_tracking:
                data.qpos[thoracic_address:thoracic_address+4] = target[thoracic_address:thoracic_address+4]
            data.qpos[neck_address:neck_address+4] = target[neck_address:neck_address+4]
            mj.mj_forward(model,data)
    if step == 0 and args.start_in_pose:
        data.qpos[7:] = target[7:]
        mj.mj_forward(model, data)
        clearance = min(mj.mj_geomDistance(model, data, floor_id, geom, 2., None) for geom in sole_side)
        data.qpos[2] -= clearance
        mj.mj_forward(model, data)
    if args.whole_body_balance:
        supported_jac.fill(0)
    if args.support_lean or args.load_weighted or args.whole_body_balance:
        if args.center_over_shoe:
            contact_x = []
            stance_moment = 0.
            total_x_moment = 0.
        if args.sole_section_compensation:
            section_moment=np.zeros(2)
        stance_load = np.zeros(2)
        weight = moment = 0.
        wrench = np.zeros(6)
        for k, c in enumerate(data.contact):
            if floor_id in c.geom and any(g in sole_side for g in c.geom):
                mj.mj_contactForce(model, data, k, wrench)
                side = next(sole_side[g] for g in c.geom if g in sole_side)
                if args.whole_body_balance and wrench[0] > 0:
                    sole = next(g for g in c.geom if g in sole_side)
                    mj.mj_jac(model, data, contact_jac, None, c.pos, model.geom_bodyid[sole])
                    supported_jac += wrench[0] * contact_jac
                if args.center_over_shoe and side == stance_side and wrench[0] > 1.:
                    contact_x.append(c.pos[0])
                if args.stance_pressure and side == stance_side:
                    stance_moment += wrench[0]*c.pos[0]
                if args.bilateral_landing:
                    total_x_moment += wrench[0]*c.pos[0]
                if args.sole_section_compensation:
                    section_moment[side]+=section_index[next(g for g in c.geom if g in sole_side)]*wrench[0]
                stance_load[side] += wrench[0]
                weight += wrench[0]
                moment += wrench[0] * c.pos[1]
        if args.load_scaled_compensation:
            # Full scale requires balanced support of at least the body weight.
            bilateral=np.clip(2*min(stance_load)/max(weight,body_weight),0.,1.)
            desired_fraction=bilateral**2
            if args.sole_section_compensation:
                center=section_moment/np.maximum(stance_load,1e-9)
                desired_fraction*=np.clip(1-np.abs(center-2.5)/2.5,0.,1.).min()
            load_fraction += (1-np.exp(-model.opt.timestep/.04))*(desired_fraction-load_fraction)
        if args.support_lean and weight > 20:
            offset = moment / weight - data.subtree_com[ids[0], 1]
            lean = np.clip(2.5 * offset - .3 * data.qvel[1], -.45, .45)
            if args.reach_aware_lean:
                lean *= lumbar_fraction
            if args.forward_balance_lean:
                ankle_y = data.xpos[[ids[7],ids[8]],1].mean()
                forward = (data.subtree_com[ids[0],1]-ankle_y)/args.body_scale
                # Gradually engage torso balance 6 to 12 cm ahead of the
                # ankles in reference-rig units. Leave ordinary sway alone.
                lean *= np.clip((forward-.06)/.06,0,1)
            if args.source_lean:
                up = data.xmat[ids[0]].reshape(3,3)[:,2]
                pelvis_lean = np.arctan2(up[1], up[2])
                lean = np.clip(lean + np.interp(data.time, times, source_lean) - pelvis_lean, -.6, .6)
            addr = int(model.joint('joint_lumbar').qposadr[0])
            target[addr:addr+4] = [np.cos(lean/2), -np.sin(lean/2), 0, 0]
    if args.track_weight_shift:
        transfer_clock = data.time
        if args.load_gated_lift:
            ready = weight > 20 and stance_load.min() > 0 and stance_load[stance_side] >= .65*weight
            if args.pressure_transfer or args.stance_load_gate:
                # A naturally unloaded swing foot is admissible once the stance foot demonstrably supports the body.
                ready = weight > .75*body_weight and stance_load[stance_side] >= .65*weight
            if args.center_over_shoe:
                center = data.subtree_com[ids[0],0]
                center_speed = (center - previous_center) / model.opt.timestep
                previous_center = center
                margin = min(center-min(contact_x), max(contact_x)-center) if contact_x else None
                ready = (ready and margin is not None and margin >= .003*args.body_scale
                         and abs(center_speed) <= .03*args.body_scale)
                if (step+1) % capture_stride == 0:
                    center_samples.append(dict(time_s=data.time, com_x_m=center, speed_m_s=center_speed,
                                               margin_m=margin, ready=bool(ready)))
            if not ready:
                load_since = None
            elif load_since is None:
                load_since = data.time
            if lift_started is None and data.time >= lift_onset and ready and data.time-load_since >= .5:
                lift_started = data.time
            transfer_clock = (min(data.time, lift_onset) if lift_started is None
                              else lift_onset + data.time-lift_started)
            if args.source_timed_lift:
                transfer_clock = data.time
            # Symmetric sagittal flexion shortens the free leg while the stance leg retains its posture.
            fraction = 0. if lift_started is None else np.interp(transfer_clock,times,lift_fraction)
            if args.source_timed_lift and lift_started is not None:
                blend = np.clip((data.time-lift_started)/.25,0,1)
                fraction *= blend*blend*(3-2*blend)
            if args.finish_transfer and transfer_clock > times[-1]:
                fraction *= np.clip(1-(transfer_clock-times[-1])/.35,0,1)
            if (args.landing_transfer and landing_time is None and lift_started is not None
                    and transfer_clock > times[np.argmax(lift_fraction)] and fraction < .03
                    and stance_load[free_side] > .03*weight and weight > 20):
                landing_time = data.time
            half_bend = np.arccos(1 - fraction)
            target[swing_hip:swing_hip+4] = [np.cos(half_bend/2), np.sin(half_bend/2), 0, 0]
            target[swing_knee] = 2*half_bend
        shift = np.clip(np.interp(transfer_clock,times,lateral_path),-stance_half_width,stance_half_width)
        tilt = np.clip(shift / .18, -lumbar.range[1], lumbar.range[1])
        if args.center_over_shoe:
            # Ramp the lateral demand gradually as the requested transfer begins.
            ramp = np.clip((data.time-.5)/3., 0., 1.)
            if args.source_timed_lift:
                ramp = np.clip(data.time/transfer_duration,0.,1.)
            if args.planned_stance:
                transfer = 1. if stance_side else -1.
            else:
                transfer = np.interp(transfer_clock,times,lateral_path) / source_transfer
            shift = transfer * stance_half_width * ramp*ramp*(3-2*ramp)
            if args.anticipate_landing and lift_started is not None and transfer_clock > peak_time and fraction < .99*peak_lift:
                if anticipated_s is None:
                    anticipated_s = data.time
                shift *= fraction/peak_lift
            if args.hip_transfer:
                hip_distance = shift
                if args.brake_transfer:
                    height = max(data.subtree_com[ids[0],2]-data.xpos[ids[7+stance_side],2], .01)
                    brake_time = np.sqrt(height / abs(model.opt.gravity[2]))
                    hip_distance = np.clip(initial_ankle_midpoint + shift - center - brake_time*center_speed,
                                           -stance_half_width, stance_half_width)
                if args.source_timed_lift:
                    # Feed forward the hip roll needed to carry the pelvis toward the stance ankle.
                    # Fade into the existing single-support correction after the gate opens.
                    preparation = 1. if lift_started is None else max(0.,1-(data.time-lift_started)/.6)
                    if args.transfer_gain is None:
                        hip_distance = np.clip(hip_distance+shift*preparation,-stance_half_width,stance_half_width)
                    else:
                        hip_distance = np.clip(hip_distance*(1+(args.transfer_gain-1)*preparation),
                                               -stance_half_width,stance_half_width)
                roll = np.arctan2(hip_distance,leg_height)
                roll_quat = np.array([np.cos(roll/2),0.,np.sin(roll/2),0.])
                for hip in transfer_hips:
                    pitch_quat = target[hip:hip+4].copy() if hip == swing_hip else model.qpos0[hip:hip+4]
                    mj.mju_mulQuat(target[hip:hip+4],roll_quat,pitch_quat)
            error = (initial_ankle_midpoint + shift - center) / args.body_scale
            lean_integral = np.clip(lean_integral + error * model.opt.timestep, -.3, .3)
            if args.landing_transfer and landing_time is not None:
                lean_integral *= np.exp(-model.opt.timestep/.65)
            tilt = np.clip(3.*error + 2.*lean_integral - .6*center_speed/args.body_scale, -.65, .65)
        if args.fixed_shift_origin:
            tilt = 0.
        target[lumbar_address:lumbar_address+4] = [np.cos(tilt/2),0,np.sin(tilt/2),0]
    if args.swing_path and lift_started is not None and fraction>0:
        # The stance controller owns the legs at touchdown. Fade to the recorded
        # direction as the swing foot rises, retaining a continuous motor command.
        weight_path = args.swing_path*np.clip(fraction/.04,0,1)*np.clip((data.time-lift_started)/.25,0,1)
        tick = min(data.time,times[-1])
        pelvis = Rotation.from_quat(data.xquat[ids[0]],scalar_first=True)
        desired_hip = pelvis.inv()*hip_path(tick)
        swing = desired_hip.as_rotvec()
        angle = np.linalg.norm(swing)
        if angle>hip_limit:
            desired_hip = Rotation.from_rotvec(swing*(hip_limit/angle))
            swing_limited_ticks += 1
        standing_hip = Rotation.from_quat(target[swing_hip:swing_hip+4],scalar_first=True)
        change = (standing_hip.inv()*desired_hip).as_rotvec()
        target[swing_hip:swing_hip+4] = (standing_hip*Rotation.from_rotvec(weight_path*change)).as_quat(scalar_first=True)
        target[swing_knee] += weight_path*(np.interp(tick,times,knee_path)-target[swing_knee])
    if args.bend_cycle:
        phase = np.clip((data.time - 1.) / 4., 0., 1.)
        knee_angle = np.deg2rad(44.) * np.sin(np.pi * phase) ** 2
        for hip, knee in leg_addresses:
            target[hip:hip+4] = [np.cos(knee_angle / 4), np.sin(knee_angle / 4), 0, 0]
            target[knee] = knee_angle
    if args.ankle_balance:
        feet_y = np.mean(data.xpos[[ids[7], ids[8]], 1])
        # Keep pelvis near the feet during stance; positive ankle torque pitches the body forward.
        correction = 1.8 * (feet_y - data.qpos[1]) - 0.4 * data.qvel[1]
        if args.com_ankles or (args.landing_com_ankles and landing_time is not None):
            mj.mj_subtreeVel(model,data)
            correction = 1.8*(feet_y + neutral_offset - data.subtree_com[ids[0],1]) - .4*data.subtree_linvel[ids[0],1]
        if args.pelvis_fore_aft and weight>20:
            mj.mj_subtreeVel(model,data)
            shares=stance_load/weight
            heel_y=shares @ data.xpos[ids[7:9],1]-.035*args.body_scale
            toe_y=shares @ data.xpos[ids[10:12],1]-.025*args.body_scale
            requested_y=np.interp(data.time,times,leg_points[:,0,1])+pelvis_to_com_y
            ramp=np.clip(data.time/1.5,0.,1.)
            com_goal_y=np.clip(neutral_com_y+(requested_y-neutral_com_y)*ramp*ramp*(3-2*ramp),heel_y,max(heel_y,toe_y))
            com_error_y=com_goal_y-data.subtree_com[ids[0],1]
            correction=1.8*com_error_y-.4*data.subtree_linvel[ids[0],1]
        if args.moving_ankle_reference:
            correction += .4*np.interp(data.time,times,target_speed)
        if args.size_aware_gains:
            correction /= args.body_scale
        correction *= ankle_multiplier
        if args.bend_cycle:
            correction += knee_angle / 2
        for ankle in ankles:
            target[int(ankle.qposadr[0])] = np.clip(correction, *ankle.range)
    if args.swing_pitch and lift_started is not None:
        ankle = ankles[free_side]
        address = int(ankle.qposadr[0])
        elevation = np.arcsin(np.clip(data.xmat[ids[7+free_side],7],-1,1))
        blend = np.clip(fraction/.03,0,1)
        target[address] = np.clip((1-blend)*target[address] + blend*(data.qpos[address]-elevation), *ankle.range)
    if args.level_shoes:
        for joint,body in zip(roll_ankles,ids[7:9]):
            address = int(joint.qposadr[0])
            lateral_elevation = np.arcsin(np.clip(data.xmat[body].reshape(3,3)[2,0],-1,1))
            target[address] = np.clip(data.qpos[address] + lateral_elevation, *joint.range)
    mj.mj_differentiatePos(model,qerr,1.,data.qpos,target)
    data.ctrl[:]=gains*qerr[dofs]
    if args.arm_gravity and not args.stance_feedforward:
        gravity_data.qpos[:] = data.qpos
        mj.mj_fwdPosition(model, gravity_data)
        mj.mj_fwdVelocity(model, gravity_data)
        data.ctrl[arm_motors] += gravity_data.qfrc_bias[dofs[arm_motors]]
    if args.arm_velocity or args.leg_velocity:
        if step > 0:
            mj.mj_differentiatePos(model, target_velocity, model.opt.timestep, previous_target, target)
            data.ctrl[:] += velocity_damping * target_velocity[dofs]
        previous_target[:] = target
    if args.lateral_balance:
        feet_x = np.mean(data.xpos[[ids[7], ids[8]], 0])
        hip_torque = args.hip_gains[0] * (data.qpos[0] - feet_x) + args.hip_gains[1] * data.qvel[0]
        shares = (0.5, 0.5)
        if args.load_weighted:
            shares = stance_load / weight if weight > 20 else (0., 0.)
        for side, share in zip(('left', 'right'), shares):
            data.ctrl[model.actuator('torque_' + side + '_hip_1').id] += hip_torque * share
    if args.whole_body_balance and weight > 20:
        mj.mj_jacSubtreeCom(model, data, com_jac, ids[0])
        relative_jac = (com_jac - supported_jac / weight)[:2]
        displacement = stance_center - data.subtree_com[ids[0], :2]
        if args.track_weight_shift:
            displacement[0] += shift
            if args.fixed_shift_origin:
                displacement[0] = initial_ankle_midpoint + shift - data.subtree_com[ids[0], 0]
        force = 1000 * displacement - 300 * (relative_jac @ data.qvel)
        if args.standing_controller:
            force[0] = args.lateral_stiffness * displacement[0] - args.lateral_damping * (relative_jac[0] @ data.qvel)
            if args.pelvis_fore_aft:
                force[1] = 1000*com_error_y-300*(relative_jac[1]@data.qvel)
            elif not args.fore_aft_balance:
                force[1] = 0
        if args.size_aware_gains:
            force *= mass_ratio / args.body_scale
        correction = relative_jac[:, dofs].T @ force
        data.ctrl[:] += correction
        balance_peak = np.maximum(balance_peak, np.abs(correction))
    if args.ankle_moment and weight > 20:
        mj.mj_subtreeVel(model,data)
        ankle_center = data.xpos[[ids[7],ids[8]]].mean(axis=0)
        forward_offset = data.subtree_com[ids[0],1] - ankle_center[1]
        height = max(.01, data.subtree_com[ids[0],2] - ankle_center[2])
        restoring_offset = forward_offset - rest_com_offset
        speed = data.subtree_linvel[ids[0],1]
        pressure_offset = forward_offset + .6*restoring_offset + .8*np.sqrt(height/abs(model.opt.gravity[2]))*speed
        data.ctrl[ankle_motors] -= body_weight * pressure_offset * stance_load / weight
    if args.pressure_transfer and weight > 20 and (lift_started is None or data.time < lift_started+.3):
        # Generate the lateral acceleration via the measured floor pressure. In an inverted
        # pendulum the pressure goes beyond the moving COM to decelerate it over the shoe.
        load_center = np.dot(stance_load,data.xpos[ids[7:9],0])/weight
        measured = total_x_moment/weight
        h = max(.01,data.subtree_com[ids[0],2]-data.xpos[ids[7+stance_side],2])
        desired = center+.8*(center-(initial_ankle_midpoint+shift))+1.8*np.sqrt(h/abs(model.opt.gravity[2]))*center_speed
        radius = .024*args.body_scale
        desired = np.clip(desired,load_center-radius,load_center+radius)
        lever = desired-load_center+.4*(desired-measured)
        blend = 1. if lift_started is None else 1.-np.clip((data.time-lift_started)/.3,0,1)
        data.ctrl[landing_motors] += blend*stance_load*lever
    if args.stance_pressure and lift_started is not None and stance_load[stance_side] > 20:
        normal = stance_load[stance_side]
        ankle_x = data.xpos[ids[7+stance_side],0]
        cop = stance_moment/normal
        # Place pressure ahead of outward center-of-mass motion to brake the inverted pendulum.
        offset = center - ankle_x
        height = max(data.subtree_com[ids[0],2] - data.xpos[ids[7+stance_side],2], .01)
        desired_center_offset = 0.
        if args.anticipate_landing and anticipated_s is not None:
            desired_center_offset = initial_ankle_midpoint + shift - ankle_x
        desired_offset = np.clip(1.5*offset - .5*desired_center_offset + 1.5*np.sqrt(height/abs(model.opt.gravity[2]))*center_speed,
                                 -.024*args.body_scale, .024*args.body_scale)
        pressure_error = desired_offset - (cop-ankle_x)
        if args.sole_pressure_integral and landing_time is None:
            # Compensate steady error between requested and measured pressure on the loaded sole.
            # Limit the correction to half the existing available roll lever.
            limit = .012*args.body_scale
            pressure_bias = np.clip(pressure_bias+args.sole_pressure_integral*model.opt.timestep*pressure_error,-limit,limit)
        requested = normal*(desired_offset + .4*pressure_error+pressure_bias)
        blend = np.clip((data.time-lift_started)/.3, 0., 1.)
        if args.landing_transfer and landing_time is not None:
            blend *= 1-np.clip((data.time-landing_time)/.8,0.,1.)
        data.ctrl[pressure_motor] += blend*requested
        if (step+1) % capture_stride == 0:
            pressure_trace.append(dict(time_s=data.time,normal_N=normal, measured_offset_m=cop-ankle_x,
                                       desired_offset_m=desired_offset, added_torque_Nm=blend*requested))
    if args.bilateral_landing and landing_time is not None and weight > 20:
        elapsed = data.time-landing_time
        # Accelerate toward the midpoint by moving pressure to the opposite side of the mass center.
        ankles_x = data.xpos[ids[7:9],0]
        load_center = np.dot(stance_load,ankles_x)/weight
        measured = total_x_moment/weight
        height = max(data.subtree_com[ids[0],2]-data.xpos[ids[7+stance_side],2],.01)
        midpoint = ankles_x.mean()
        desired = center + .8*(center-midpoint) + 1.8*np.sqrt(height/abs(model.opt.gravity[2]))*center_speed
        desired = np.clip(desired,load_center-.024*args.body_scale,load_center+.024*args.body_scale)
        blend = np.clip(elapsed/.8,0.,1.)
        lever = desired-load_center+.4*(desired-measured)
        data.ctrl[landing_motors] += blend*stance_load*lever
        if (step+1) % capture_stride == 0:
            landing_trace.append(dict(time_s=data.time,desired_x_m=desired,measured_x_m=measured,
                                      com_x_m=center,midpoint_x_m=midpoint,stance_share=stance_load[stance_side]/weight))
    if args.pelvis_feedback and weight > 20:
        up = data.xmat[ids[0]].reshape(3,3)[:,2]
        backward_pitch = np.arctan2(-up[1], up[2])
        correction_nm = 900 * backward_pitch + 100 * data.qvel[3]
        for side, share in zip(('left','right'), stance_load / weight):
            motor = model.actuator('torque_' + side + '_hip_0').id
            data.ctrl[motor] += share * correction_nm
    if args.stance_drive and weight > 20:
        demand = np.clip(300 * (np.interp(data.time, times, target_speed) - data.qvel[1]), -350, 350)
        for body, share in zip((ids[7], ids[8]), stance_load / weight):
            mj.mj_jacBody(model, data, jacobian, None, body)
            data.ctrl[:] -= jacobian[1,dofs] * demand * share
    if args.swing_foot:
        for index, (hip, ankle, motors, offset, velocity) in enumerate(swing_legs):
            unloaded = np.clip(1 - stance_load[index] / 30., 0., 1.)
            if unloaded == 0 or stance_load[1-index] < 30:
                continue
            mj.mj_jacBody(model, data, jacobian, None, ankle)
            mj.mj_jacBody(model, data, hip_jac, None, hip)
            relative = (jacobian - hip_jac)[1:]
            actual = (data.xpos[ankle] - data.xpos[hip])[1:]
            desired = np.array([np.interp(data.time, times, v) for v in offset.T])
            desired[1] = max(desired[1], .13 * args.body_scale - data.xpos[hip, 2])
            speed = np.array([np.interp(data.time, times, v) for v in velocity.T])
            force = 1800 * (desired - actual) + 80 * (speed - relative @ data.qvel)
            force *= unloaded * min(1., 350 / max(1., np.linalg.norm(force)))
            data.ctrl[motors] += relative[:, dofs[motors]].T @ force
    if args.pelvis_upright and weight > 20:
        mj.mj_jacBody(model,data,None,rotational_jac,ids[0])
        orientation = Rotation.from_matrix(data.xmat[ids[0]].reshape(3,3))
        delta = (initial_orientation * orientation.inv()).as_rotvec()
        angular_velocity = rotational_jac @ data.qvel
        for foot, share in zip(ids[7:9], stance_load / weight):
            mj.mj_jacBody(model,data,None,foot_rotation,foot)
            rotational_jac -= share*foot_rotation
        # Torque/weight has units of length; use stature-scaled moment arms.
        moment_arm = np.clip(.7*delta-.13*angular_velocity,-.12,.12)
        data.ctrl[:] += rotational_jac[:,dofs].T @ (body_weight*args.body_scale*moment_arm)
    if args.stance_feedforward:
        inverse_controller.feedforward(data,target_velocity,stance_load,arm_motors)
    if args.standing_inverse_dynamics:
        inverse_controller.apply(data,qerr,target_velocity,stance_load)
    if args.audit_floor_loads:
        # implicitfast evaluates the contacts at the beginning of the step.
        audit_velocity = data.qvel.copy()
    mj.mj_step(model,data)
    if args.mass_profile:
        for idx, contact_point in enumerate(data.contact):
            if floor_id in contact_point.geom:
                other = next(int(g) for g in contact_point.geom if g != floor_id)
                mj.mj_contactForce(model,data,idx,step_wrench)
                step_loads[step,sole_side.get(other,2)] += step_wrench[0]
    if args.audit_floor_loads:
        for foot, geoms in enumerate(sole_geoms):
            sole_clearance[step, foot] = min(mj.mj_geomDistance(model, data, floor_id, geom, 10., None)
                                             for geom in geoms)
        for k,c in enumerate(data.contact):
            if floor_id in c.geom:
                other = c.geom[1] if c.geom[0]==floor_id else c.geom[0]
                mj.mj_contactForce(model,data,k,audit_wrench)
                side = sole_side.get(other,2)
                integrated_loads[step,side] += audit_wrench[0]
                if side<2 and audit_wrench[0]>0:
                    mj.mj_jac(model,data,audit_jacobian,None,c.pos,model.geom_bodyid[other])
                    tangent = c.frame.reshape(3,3)[1:] @ (audit_jacobian @ audit_velocity)
                    speed_times_load[step,side] += np.linalg.norm(tangent)*audit_wrench[0]
                    deepest_contact[step,side] = max(deepest_contact[step,side],-c.dist)
    if (step + 1) % capture_stride == 0:
        capture_times.append((step + 1) * model.opt.timestep)
        mj.mj_forward(model,data)
        real.append(data.xpos[ids].copy())
        torque.append(data.actuator_force.copy())
        contact.append(data.ncon)
        loads = np.zeros(3)  # left sole, right sole, other floor contacts
        surface_load = {}
        loaded_y = []
        sole_forward_N = 0.
        wrench = np.zeros(6)
        for index, collision in enumerate(data.contact):
            if floor_id in collision.geom:
                other = next(int(g) for g in collision.geom if g != floor_id)
                mj.mj_contactForce(model, data, index, wrench)
                loads[sole_side.get(other, 2)] += wrench[0]
                if wrench[0] > 0:
                    name = model.geom(other).name
                    surface_load[name] = surface_load.get(name, 0.) + float(wrench[0])
                if other in sole_side:
                    world_force = collision.frame.reshape(3,3).T @ wrench[:3]
                    sole_forward_N += world_force[1] if collision.geom[0] == floor_id else -world_force[1]
                if other in sole_side and wrench[0] > 1:
                    loaded_y.append(float(collision.pos[1]))
        if args.ankle_balance:
            support_samples.append(dict(time_s=round(data.time,3), com_y_m=float(data.subtree_com[ids[0],1]),
                rear_loaded_contact_y_m=min(loaded_y, default=None), front_loaded_contact_y_m=max(loaded_y, default=None),
                sole_forward_N=float(sole_forward_N), sole_load_N=loads[:2].tolist(), ankle_torque_Nm=[float(data.actuator_force[model.actuator('torque_'+side+'_ankle_0').id]) for side in ('left','right')]))
        surface_loads.append(surface_load)
        ground_loads.append(loads)
        if args.load_scaled_compensation:
            fraction_samples.append(fraction)
        targets.append(target.copy())
        realized_qpos.append(data.qpos.copy())
        mj.mj_differentiatePos(model,qerr,1.,data.qpos,target)
        errors.append([np.linalg.norm(qerr[a:a+3]) for a in
                       [model.jnt_dofadr[model.joint('joint_'+s+'_shoulder').id] for s in ('left','right')]])
out=folder/(('lateral-elbow-trial' if args.elbows else 'lateral-trial') if args.lateral else 'elbow-trial' if args.elbows else 'arm-trial')
if args.hip_pitch:
    out = out.with_name(out.name + '-pitch')
if args.kimodo:
    out = source.parent/('actuated-initial-speed' if args.initial_forward_speed else 'actuated')
if args.ankle_balance:
    out = out.with_name(out.name + "-ankle-balance")
if args.support_lean:
    out = out.with_name(out.name + "-support-lean")
if args.pelvis_feedback:
    out = out.with_name(out.name + "-pelvis")
if args.start_in_pose:
    out = out.with_name(out.name + "-posed")
if args.source_lean:
    out = out.with_name(out.name + "-source-lean")
if args.moving_ankle_reference:
    out = out.with_name(out.name + "-moving-reference")
if args.stance_drive:
    out = out.with_name(out.name + "-drive")
if args.wave:
    out=source.parent/('actuated-ankle' if args.ankle_balance else 'actuated')
if args.elevation_only:
    out=source.parent/('elevation-only-ankle' if args.ankle_balance else 'elevation-only')
if args.lateral_balance:
    out = out.with_name(out.name + "-hip-roll")
    if tuple(args.hip_gains) != (300, 70):
        out = out.with_name(out.name + "-%g-%g" % tuple(args.hip_gains))
if args.load_weighted:
    out = out.with_name(out.name + "-load-weighted")
if args.whole_body_balance:
    out = out.with_name(out.name + "-whole-body")
if args.standing_controller:
    out = source.parent / "standing-controller"
if args.head_calibration:
    out = out.with_name(out.name+"-neck-"+hashlib.sha256(calibration_bytes).hexdigest()[:8])
if args.chest_tracking:
    out = out.with_name(out.name+f"-chest{args.chest_tracking:g}")
if args.capture_hz != 20:
    out = out.with_name(f"{out.name}-{args.capture_hz}hz")
if args.lateral_stiffness != 1000:
    out = out.with_name(f"{out.name}-k{args.lateral_stiffness:g}")
if args.lateral_damping != 300:
    out = out.with_name(f"{out.name}-d{args.lateral_damping:g}")
if args.world_arm_targets:
    out = out.with_name(out.name + "-world")
if args.torso_compensation:
    out = out.with_name(out.name + f"-torso-comp{args.torso_compensation:g}")
if args.load_scaled_compensation:
    out = out.with_name(out.name + "-load-scaled")
if args.sole_section_compensation:
    out=out.with_name(out.name+"-sections")
if args.reach_aware_compensation:
    out = out.with_name(out.name + "-reach-taper")
if args.pitch_only_compensation:
    out=out.with_name(out.name+"-pitch")
if arm_gain_scale!=1.:
    out = out.with_name(out.name + f"-arms{arm_gain_scale:g}x")
if args.preserve_heading:
    out = out.with_name(out.name + "-heading")
if args.fore_aft_balance:
    out = out.with_name(out.name + "-fore-aft")
if args.arm_velocity:
    out = out.with_name(out.name + "-arm-velocity" + (str(args.arm_velocity) if args.arm_velocity!=1 else ""))
if args.arm_preview_ms:
    out=out.with_name(out.name+f"-preview{args.arm_preview_ms}ms")
if args.match_arm_lengths:
    out = out.with_name(out.name + "-match-lengths")
if args.fit_arm_path:
    out = out.with_name(out.name + "-fit-path")
if args.arm_gravity:
    out = out.with_name(out.name + "-arm-gravity")
if resized:
    out = out.with_name(f"{out.name}-body{args.body_scale}-arm{args.arm_ratio}")
if radius_ratio != args.arm_ratio:
    out = out.with_name(f"{out.name}-radius{radius_ratio}")
if proportions != (1., 1., 1.):
    out = out.with_name(f"{out.name}-thigh{args.thigh_ratio}-shin{args.shin_ratio}-torso{args.torso_ratio}")
if args.size_aware_gains:
    out = out.with_name(out.name + "-scaled-gains")
if args.bend_cycle:
    out = out.with_name(out.name + "-bend")
if args.track_weight_shift:
    out = out.with_name(out.name + "-weight-shift")
if args.source_timed_lift:
    out = out.with_name(out.name+"-source-time")
    if args.transfer_gain is not None:
        out = out.with_name(out.name+f"-g{args.transfer_gain:g}")
if args.pressure_transfer:
    out = out.with_name(out.name+"-cop")
if args.support_lead != .65:
    out = out.with_name(out.name+f"-lead{args.support_lead:g}")
if args.sole_pressure_integral:
    out=out.with_name(out.name+f"-pi{args.sole_pressure_integral:g}")
if args.pelvis_fore_aft:
    out = out.with_name(out.name+"-pelvis-y")
if args.swing_path:
    out = out.with_name(out.name+f"-swing{args.swing_path:g}")
if args.stance_load_gate:
    out = out.with_name(out.name+"-stance-load")
if args.load_gated_lift:
    out = out.with_name(out.name + '-gated-' + args.load_gated_lift)
if args.center_over_shoe:
    out = out.with_name(out.name + "-center")
if args.hip_transfer:
    out = out.with_name(out.name + "-hips")
if args.brake_transfer:
    out = out.with_name(out.name + "-brake")
if args.fixed_shift_origin:
    out = out.with_name(out.name + "-fixed-origin")
if args.ankle_feedback_scale != 1:
    out = out.with_name(out.name + f'-ankle-feedback{args.ankle_feedback_scale:g}')
if args.reach_aware_ankles:
    out = out.with_name(out.name + '-reach-aware-ankles')
if args.forward_balance_lean:
    out = out.with_name(out.name+'-forward-lean')
elif args.reach_aware_lean:
    out = out.with_name(out.name+('-quadratic-lean' if args.quadratic_lean_taper else '-reach-aware-lean'))
elif args.standing_controller and args.support_lean:
    out = out.with_name(out.name+'-support-lean')
if args.swing_foot:
    out = out.parent / "swing-foot-trials" / (out.name + "-swing-foot")
elif args.leg_velocity:
    out = out.parent / "leg-velocity-trials" / (out.name + "-leg-velocity")
elif resized and args.kimodo:
    out = out.parent / "size-trials" / out.name
if args.finish_transfer:
    out = out.with_name(out.name+'-settle')
if args.planned_stance:
    out = out.with_name(out.name+'-stance')
if args.landing_com_ankles:
    out = out.with_name(out.name+'-com-return')
if args.anticipate_landing:
    out = out.with_name(out.name + '-early')
if args.bilateral_landing:
    out = out.with_name(out.name + '-bilateral')
if args.landing_transfer:
    out = out.with_name(out.name + '-landing')
if args.swing_pitch:
    out = out.with_name(out.name + '-swing-pitch')
if args.stance_pressure:
    out = out.with_name(out.name + '-pressure')
if args.level_shoes:
    out = out.with_name(out.name + "-level")
if args.com_ankles:
    out = out.with_name(out.name+'-com-ankles')
if args.mass_profile:
    out = out.with_name(out.name+"-"+args.mass_profile)
    if args.mass_seed is not None or args.mass_scale != 1.:
        out = out.with_name(f"{out.name}-mass{args.mass_scale:g}-seed{args.mass_seed}")
if args.pelvis_upright:
    out = out.with_name(out.name+"-upright")
if args.stance_feedforward:
    out = out.with_name(out.name+"-stance-ff")
if args.standing_inverse_dynamics:
    out = out.with_name(out.name+"-inverse-dynamics")
if args.ankle_moment:
    out = out.with_name(out.name+"-ankle-moment")
if args.trial_rig:
    out = out.with_name(out.name + '-' + xml.stem)
if args.audit_floor_loads:
    zup=np.asarray(real)
    yup=zup[:,:,[0,2,1]].copy()
    yup[:,:,2]*=-1
    np.savez_compressed(args.audit_floor_loads, floor_normal_N=integrated_loads,
                        sole_tangential_speed_m_s=np.divide(speed_times_load,integrated_loads[:,:2],
                            out=np.full_like(speed_times_load,np.nan),where=integrated_loads[:,:2]>0),
                        deepest_loaded_contact_m=deepest_contact, sole_floor_distance_m=sole_clearance,
                        timestep_s=model.opt.timestep,sample_time_s=capture_times,
                        positions_y_up=yup,target_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    sys.exit(0)
trial_name = out.name
if len(trial_name.encode()) > 255:
    # Some combinations of rig proportions and controller settings exceed NAME_MAX.
    suffix = hashlib.sha256(trial_name.encode()).hexdigest()[:20]
    out = out.with_name(trial_name[:120]+"-"+suffix)
out.mkdir(parents=True, exist_ok=True)
if args.trial_rig and not resized:
    (out/'actuated_model.xml').write_bytes(xml.read_bytes())
if resized or args.mass_profile:
    (out / "actuated_model.xml").write_bytes(resized_xml)
(out/"surface-loads.json").write_text(json.dumps(surface_loads, indent=2)+"\n")
if support_samples:
    (out/"support.json").write_text(json.dumps(support_samples,indent=2)+"\n")
zup=np.array(real);assert np.isfinite(zup).all()
yup=zup[:,:,[0,2,1]].copy();yup[:,:,2]*=-1
np.savez_compressed(out/'motion.npz',positions_y_up=yup,targets_qpos=targets,realized_qpos=realized_qpos,actuator_force_nm=torque,
                    ground_normal_N_left_right_other=ground_loads,contacts=contact,time_s=capture_times,shoulder_error_rad=errors)
report=dict(scope='Generated upper-arm elevation projected into the frontal plane; other actuated joints servo to neutral; root unactuated.',
    capture_hz=args.capture_hz,source_hz=source_hz,steps=steps,timestep_s=model.opt.timestep,mujoco=mj.__version__,gravity=model.opt.gravity.tolist(),
    root_height_min_m=float(zup[:,0,2].min()),root_height_final_m=float(zup[-1,0,2]),
    shoulder_rms_deg=float(np.degrees(np.sqrt(np.mean(np.square(errors))))),
    peak_toe_horizontal_displacement_from_first_sample_m=float(np.linalg.norm(zup[:,10:12,:2]-zup[:1,10:12,:2],axis=2).max()),
    target_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),rig_sha256=hashlib.sha256(xml.read_bytes()).hexdigest())
if args.sole_pressure_integral:
    report["sole_pressure_integral"] = dict(gain_per_s=args.sole_pressure_integral,lever_limit_m=.012*args.body_scale,
                                             final_bias_m=float(pressure_bias))
if args.pelvis_fore_aft:
    report["pelvis_fore_aft"] = "Track calibrated source pelvis depth through the load-weighted support interval."
if args.swing_path:
    report["swing_path"] = dict(blend=args.swing_path,hip_limit_ticks=swing_limited_ticks,
                                 method="Free-root joint-limited landmark fit; world hip orientation and local knee flexion.")
if trial_name != out.name:
    report["full_trial_name"] = trial_name
if args.head_calibration:
    if args.chest_tracking:
        report["chest_tracking"] = dict(fraction=args.chest_tracking, limited_ticks=chest_limit_ticks, steps=steps)
    report["neck_target"] = dict(neutral_ray=neutral_ray, calibration_sha256=hashlib.sha256(calibration_bytes).hexdigest(),
                                 peak_requested_rad=float(np.arccos(cosine).max()), method="minimum swing in the chest frame")
if args.standing_controller or args.kimodo:
    from body_size import target_leg_metrics
    report["leg_tracking"] = target_leg_metrics(p, yup, times, np.asarray(capture_times))
    report.update(body_scale=args.body_scale, arm_ratio=args.arm_ratio, arm_radius_ratio=radius_ratio, thigh_ratio=args.thigh_ratio, shin_ratio=args.shin_ratio, torso_ratio=args.torso_ratio, mass_kg=float(model.body_mass.sum()))
if args.standing_controller:
    from body_size import target_reach_metrics
    report["reach"] = target_reach_metrics(p, yup, times, np.asarray(capture_times))
if args.mass_profile:
    report["segment_masses"] = mass_record
    sole_only = (step_loads[:,:2].sum(1)>0) & (step_loads[:,2]==0)
    report["integrated_floor_support"] = dict(steps=steps, sole_only_steps=int(sole_only.sum()),
        max_nonsole_load_N=float(step_loads[:,2].max()), no_load_steps=int((step_loads.sum(1)==0).sum()))
    np.savez_compressed(out/"floor-loads-1ms.npz",loads_N=step_loads,timestep_s=model.opt.timestep)
if resized or args.mass_profile:
    report["base_rig_sha256"] = report["rig_sha256"]
    report["rig_sha256"] = hashlib.sha256(resized_xml).hexdigest()
if args.elbows:
    report['scope']='Generated bilateral shoulder elevation and elbow bend; neutral leg targets, free root.'
if args.lateral:
    report.update(scope='Generated hip abduction, knee flexion and shoulder elevation; unactuated root.',
                  simulated_pelvis_dx_m=float(zup[-1,0,0] - model.qpos0[0]),
                  target_pelvis_lateral_m=float((p[-1,0] - p[0,0]) @ lateral))
if args.hip_pitch:
    report['scope'] += ' Includes generated hip pitch.'
if args.kimodo:
    report.update(source='Packaged SOMA30 '+('walk-and-turn' if args.kimodo_walk_turn else 'run-and-leap')+' seed 42, 30 Hz resampled at 20 Hz.',native_hz=30,
                  target_pelvis_forward_m=float(native[-1,0,2]-native[0,0,2]),
                  realized_pelvis_forward_m=float(zup[-1,0,1]-model.qpos0[1]),
                  first_nonsole_floor_load_s=next((float(t) for t, load in zip(capture_times,ground_loads) if load[2]>1), None))
if args.whole_body_balance:
    report['balance_method'] = 'Horizontal center of mass relative to load-weighted sole contacts; 1000 N/m, 300 N s/m; internal actuators only.'
    report['peak_requested_balance_torque_Nm'] = {model.actuator(i).name: float(v) for i, v in enumerate(balance_peak)}
if args.standing_controller:
    if args.load_scaled_compensation:
        report['torso_compensation_at_capture']=fraction_samples
    report['pitch_only_compensation'] = args.pitch_only_compensation
    report['torso_compensation_fraction'] = args.torso_compensation
    report['arm_position_gain_scale'] = arm_gain_scale
    report['lateral_damping_Ns_per_m'] = args.lateral_damping
    report['lateral_stiffness_N_per_m'] = args.lateral_stiffness
    axes = 'Lateral and fore-aft' if args.fore_aft_balance else 'Lateral'
    report['balance_method'] = axes + ' whole-body feedback and sagittal ankle feedback.'
    report['arm_velocity_feedforward'] = bool(args.arm_velocity)
    report['arm_velocity_fraction'] = args.arm_velocity
    report['arm_preview_ms'] = args.arm_preview_ms
if args.initial_forward_speed:
    report['initial_forward_speed_m_s'] = initial_speed
if args.lateral_balance:
    report['lateral_feedback'] = '%g Nm/m lateral pelvis offset from ankle midpoint plus %g Nm s/m lateral velocity, split across hip roll motors.' % tuple(args.hip_gains)
if args.load_weighted:
    report['hip_torque_distribution'] = 'Proportional to sole normal loads above 20 N combined load; zero correction below threshold.'
if args.ankle_balance:
    report['ankle_feedback_scale'] = ankle_multiplier
    if args.reach_aware_ankles:
        report['source_bilateral_outward_gain_arm_lengths'] = bilateral_gain
    report['ankle_feedback'] = '1.8 rad/m midpoint-of-ankles minus pelvis forward position, minus 0.4 rad*s/m times forward pelvis velocity; limited to joint range.'
    if args.com_ankles:
        report['ankle_feedback'] = ('Fore-aft whole-body COM relative to the ankle midpoint and the initial neutral offset; '
                                    'position coefficient 1.8, COM velocity coefficient -0.4, limited to ankle range.')
if args.moving_ankle_reference:
    report['ankle_feedback'] += ' Velocity term relative to source forward speed.'
if args.support_lean:
    report['lumbar_feedback'] = 'Pitch toward sole center of pressure, clamped at 0.45 rad; hold last target below 20 N.'
if args.reach_aware_lean:
    report['lumbar_pressure_gain_fraction'] = lumbar_fraction
if args.forward_balance_lean:
    report['lumbar_feedback'] += ' Gain ramps from zero to full over 0.06 to 0.12 baseline meters of forward center of mass relative to ankles.'
if args.pelvis_feedback:
    report['pelvis_feedback'] = '900 Nm/rad plus 100 Nm s/rad about pitch distributed by measured stance load; native force limits.'
if args.start_in_pose:
    report['initialization'] = 'First commanded limb configuration with lowest sole at floor; no root constraint.'
if args.source_lean:
    report['source_lean'] = 'Source pelvis-to-chest inclination minus measured pelvis tilt added to lumbar target during stance, capped at 0.6 radians.'
if args.swing_foot:
    report["swing_foot"] = "Unloaded ankle forward and vertical tracking via internal hip and knee torques, 1800 N/m, 80 Ns/m, capped at 350 N, minimum ankle center height 0.13 m times body scale."
if args.leg_velocity:
    report["leg_velocity"] = "Internal hip and knee motor damping multiplied by reference angular velocity at 1 ms."
if args.stance_drive:
    report['stance_drive'] = '300 N per m/s forward velocity error capped at 350 N, projected to internal joints by loaded ankle Jacobians.'
if args.wave:
    report['scope']='Generated bilateral arm directions and elbow bend planes, neutral lower-body targets, initialized at first arm pose; free root.'
if args.elevation_only:
    report['scope']='Generated upper-arm elevation and elbow flexion, neutral starting pose, free root and neutral leg targets.'
if args.bend_cycle:
    report['scope'] = 'MotionGPT arm source plus one authored parallel-stance bend. Unactuated root.'
    report['bend_target'] = dict(peak_knee_deg=44, start_s=1, peak_s=3, end_s=5)
if args.track_weight_shift:
    report['scope'] = 'Generated arm pose and lateral pelvis displacement relative to feet drive lumbar tilt and the lateral balance target; unactuated root.'
    report['lumbar_displacement_lever_m'] = .18
if args.fixed_shift_origin:
    report['scope'] = 'Source posture and lateral transfer with a fixed initial ankle midpoint and neutral lumbar target; free root.'
    report.pop('lumbar_displacement_lever_m', None)
if args.load_gated_lift:
    report['scope'] = 'Source lateral transfer and body-relative ankle lift through bounded joint motors with measured sole-load gate.'
    report['lift_gate'] = dict(stance=args.load_gated_lift, required_share=.65, continuous_seconds=.5,
                               target_onset_s=float(lift_onset), opened_s=lift_started,
                               final_leg_reference_s=float(transfer_clock))
if args.source_timed_lift:
    report["source_timing"] = dict(clock="original source seconds",lift_cue_s=float(lift_cue),transfer_ramp_s=float(transfer_duration),
                                    source_hz=source_hz,support_lead_s=args.support_lead, gate_blend_s=.25,transfer_gain=args.transfer_gain,
                                    pressure_transfer=args.pressure_transfer, requires_bilateral_loading=not (args.pressure_transfer or args.stance_load_gate),
                                    minimum_sole_weight_fraction=.75 if args.pressure_transfer or args.stance_load_gate else None)
if args.center_over_shoe:
    report['hip_transfer'] = bool(args.hip_transfer)
    report['brake_transfer'] = bool(args.brake_transfer)
    report['level_shoes'] = bool(args.level_shoes)
    report['lift_gate'].update(minimum_margin_m=.003*args.body_scale, max_speed_m_s=.03*args.body_scale)
    (out/'center.json').write_text(json.dumps(center_samples,indent=2)+'\n')
if args.stance_pressure:
    report['landing_transfer_s'] = landing_time
    report['planned_stance'] = args.planned_stance
    report['finish_transfer'] = args.finish_transfer
    report['landing_com_ankles'] = args.landing_com_ankles
    (out/'pressure.json').write_text(json.dumps(pressure_trace,indent=2)+'\n')
if args.bilateral_landing:
    report['anticipated_s'] = anticipated_s
    (out/'landing-pressure.json').write_text(json.dumps(landing_trace,indent=2)+'\n')
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')

if args.print_report_path:
    print(out / "report.json")
