"""Explicit native random-goal training; never inherit the old fast overrides."""
import json
import hashlib
from pathlib import Path
from scripts.local_gym.adapter.named_hand_drive import load_named_drive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROBOT_CONFIG = ROOT / 'configs/robot_71950'
HAND_DRIVE_CSV = ROBOT_CONFIG / 'named_gain_table.csv'
HAND_DRIVE_SHA256 = hashlib.sha256(HAND_DRIVE_CSV.read_bytes()).hexdigest()
HAND_DRIVE = load_named_drive(HAND_DRIVE_CSV, HAND_DRIVE_SHA256)
BRANCH = 'native_goal_D_qualified_wrist_fresh_20261129'
CANDIDATE = json.loads((ROBOT_CONFIG / 'candidate.json').read_text())
assert CANDIDATE['hand_armature'] == .0001
assert hashlib.sha256((ROOT/'assets'/CANDIDATE['asset']).read_bytes()).hexdigest() == CANDIDATE['asset_sha256']
assert all(v['armature'] == .0001 for v in HAND_DRIVE.values())
GEOMETRY = json.loads((ROBOT_CONFIG / 'reset_fk_audit.json').read_text())
TABLE_Z = 0.7687900066375732
ENV = dict(
    asset=dict(robot=CANDIDATE['asset'], table='pad99r4/bench_parked_left.urdf'),
    robotProfile=str(ROBOT_CONFIG / 'robot_profile.json'), linkerVhacdEnabled=False,
    linkerNamedHandDriveCsv=str(HAND_DRIVE_CSV), linkerNamedHandDriveSha256=HAND_DRIVE_SHA256,
    envSpacing=2.4, enableCameraSensors=False, enableDebugVis=False,
    capture_video=False, capture_viewer=False, record_data=False,
    useFixedGoalStates=False, fixedGoalStates=None, fixedGoalStatesJsonPath=None,
    useFixedInitObjectPose=False, goalObjectPose=None,
    objectStartPose=GEOMETRY['nominal_object_xy'] + [TABLE_Z + .10, 0, 0, 0, 1],
    tableResetZ=0., tableResetZRange=0., tableObjectZOffset=TABLE_Z + .10,
    resetPositionNoiseX=.1, resetPositionNoiseY=.1, resetPositionNoiseZ=.02,
    randomizeObjectRotation=True, resetDofPosRandomIntervalFingers=.1,
    resetDofPosRandomIntervalArm=.1, resetDofVelRandomInterval=.5,
    targetVolumeMins=CANDIDATE['target_volume_mins'], targetVolumeMaxs=CANDIDATE['target_volume_maxs'],
    goalSamplingType='delta', deltaGoalDistance=.1, deltaRotationDegrees=90.,
    numAssetsPerType=100, randomizeAssetOrder=True,
    objectName='handle_head_primitives',
    objectScaleNoiseMultiplierRange=[.9,1.1],
    # The frozen baseline retains observation noise with zero temporal delay.
    useObsDelay=False, obsDelayMax=1, useActionDelay=False, actionDelayMax=1,
    # Native flag couples pose noise and delay. A one-entry queue contains only
    # the current state, so this keeps pose noise with exactly zero delay.
    useObjectStateDelayNoise=True, objectStateDelayMax=1,
    objectStateXyzNoiseStd=.01, objectStateRotationNoiseDegrees=5., jointVelocityObsNoiseStd=.1,
    forceScale=20., torqueScale=2., forceOnlyWhenLifted=True, torqueOnlyWhenLifted=True,
    linVelImpulseScale=0., angVelImpulseScale=0., use_obs_dropout=False,
    handMovingAverage=.1, armMovingAverage=.1, handMovingAverageFinal=None, armMovingAverageFinal=None,
    dofSpeedScale=1.5, dofSpeedScaleFinal=None,
    liftingRewScale=20., liftingBonus=300., liftingBonusThreshold=.15,
    keypointRewScale=200., distanceDeltaRewScale=50., reachGoalBonus=1000.,
    kukaActionsPenaltyScale=.03, handActionsPenaltyScale=.003,
    objectLinVelPenaltyScale=0., objectAngVelPenaltyScale=0.,
    forceConsecutiveNearGoalSteps=True, successSteps=10,
    successTolerance=.075, targetSuccessTolerance=.01,
    toleranceCurriculumIncrement=.9, toleranceCurriculumInterval=3000,
    resetWhenDropped=True, goodResetBoundary=0, useSparseReward=False,
)


def flatten(data, prefix):
    for k,v in data.items():
        if isinstance(v,dict):
            yield from flatten(v,prefix+k+'.')
        else:
            yield prefix+k,v


def overrides(output, epochs, checkpoint='', num_envs=6144, drive_csv=None):
    pairs = dict(flatten(ENV,'++task.env.'))
    if drive_csv is not None:
        pairs['++task.env.linkerNamedHandDriveCsv'] = str(drive_csv)
    pairs.update({
        'task':'SimToolRealLSTMAsymmetric','headless':True,'seed':0,
        'multi_gpu':True,'pipeline':'gpu','sim_device':'cuda:0','rl_device':'cuda:0',
        'graphics_device_id':-1,'physics_engine':'physx','++task.sim.physx.use_gpu':True,
        'checkpoint':checkpoint,'experiment':'00_ar5_o30_native_random_goal',
        'wandb_activate':False,'capture_video':False,'force_render':False,
        '++task.env.numEnvs':num_envs,'task.task.randomize':False,
        'task.sim.physx.default_buffer_size_multiplier':25.,
        'task.sim.physx.max_gpu_contact_pairs':8388608,
        'train.params.config.multi_gpu':True,'train.params.config.good_reset_boundary':0,
        'train.params.config.use_others_experience':'lf','train.params.config.off_policy_ratio':1.,
        'train.params.config.expl_type':'mixed_expl_learn_param',
        'train.params.config.expl_reward_type':'entropy',
        'train.params.config.expl_coef_block_size':num_envs//6,
        'train.params.config.expl_reward_coef_scale':.002,
        'train.params.network.space.continuous.fixed_sigma':'coef_cond',
        'train.params.config.max_epochs':epochs,'train.params.config.save_frequency':0,
        'train.params.config.minibatch_size':24576,
        'train.params.config.central_value_config.minibatch_size':24576,
        '++train.params.config.train_dir':str(output/'training'),
    })
    def value(v):
        if isinstance(v,str): return v
        return json.dumps(v,separators=(',',':'))
    return [k+'='+value(v) for k,v in pairs.items()]
