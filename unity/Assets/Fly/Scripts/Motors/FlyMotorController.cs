using FlySimulation.Fly.Body;
using UnityEngine;

namespace FlySimulation.Fly.Motors
{
    /// <summary>
    /// Hierarchical motor interface: high-level gait commands or direct joint targets,
    /// root-body XZ velocity / yaw for walking, ballistic takeoff on jump, and
    /// Phase 10 simplified flight while airborne (thrust/yaw/climb/lift on the same 6-d bus).
    /// </summary>
    public sealed class FlyMotorController : MonoBehaviour
    {
        public enum ControlMode
        {
            HighLevelGait,
            DirectJoints
        }

        [SerializeField] private FlyBodyController body;
        [SerializeField] private ControlMode mode = ControlMode.HighLevelGait;
        [SerializeField] private ProboscisActuator proboscis;
        [SerializeField] private FlyHeadPose headPose;
        [SerializeField] private float stepFrequency = 2f;
        [SerializeField] private float stepAmplitude = 25f;
        [SerializeField] private float turnBias;
        [SerializeField] private float walkForward;
        [SerializeField] private float bodyHeightCommand = 0.5f;
        [SerializeField] private float walkSpeed = 0.18f;
        [SerializeField] private float turnSpeed = 4.0f;
        [Tooltip("|forward| below this while turning yaws the head for landmark scan.")]
        [SerializeField] private float headScanForwardMax = 0.12f;
        [Tooltip("How far the head leads the body (degrees) during a pivot landmark scan.")]
        [SerializeField] private float headScanLeadDegrees = 20f;
        [Tooltip("Ballistic peak height per full jump press (meters). ~1 cm.")]
        [SerializeField] private float jumpImpulseHeight = 0.01f;
        [Tooltip("Gravity while airborne (m/s^2). Milder than 9.81 for tiny fly scale.")]
        [SerializeField] private float jumpGravity = 5.5f;
        [SerializeField] private float jumpCooldownSeconds = 0.2f;
        [SerializeField] private float jumpTrigger = 0.5f;
        [Tooltip("Airspeed multiplier vs walkSpeed while flying.")]
        [SerializeField] private float airSpeedMul = 1.35f;
        [Tooltip("Vertical accel from full wingbeat frequency (m/s^2).")]
        [SerializeField] private float flightLiftAccel = 7.0f;
        [Tooltip("Climb/descend scale from height channel around 0.5.")]
        [SerializeField] private float flightClimbAccel = 2.0f;
        [Tooltip("Land when near ground if frequency is below this and height ≤ 0.55.")]
        [SerializeField] private float landLiftThreshold = 0.55f;
        [Tooltip("Hard cap above stand height so flight cannot hit the chamber ceiling.")]
        [SerializeField] private float maxAltitudeAboveStand = 0.06f;

        private float _phase;
        private readonly float[] _jointTargets = new float[18];
        private float _proboscisExtension;
        private float _lastEffort;
        private float _jumpCommand;
        private float _frequencyCommand = 0.5f;
        private float _verticalVel;
        private bool _airborne;
        private float _jumpCooldownRemaining;

        public float LastMotorEffort => _lastEffort;
        public ControlMode Mode => mode;
        public float WalkForward => walkForward;
        public float TurnBias => turnBias;
        public float GaitPhase => _phase;
        public bool IsAirborne => _airborne;
        public float JumpCommand => _jumpCommand;
        public float FrequencyCommand => _frequencyCommand;
        public float HeightCommand => bodyHeightCommand;
        public float VerticalVelocity => _verticalVel;

        public void Bind(FlyBodyController bodyController, ProboscisActuator proboscisActuator)
        {
            body = bodyController;
            proboscis = proboscisActuator;
            if (headPose == null && bodyController != null)
            {
                headPose = bodyController.GetComponent<FlyHeadPose>();
            }

            EnsureWings();
        }

        private void Start()
        {
            EnsureWings();
        }

        private void EnsureWings()
        {
            var wings = GetComponent<FlyWings>();
            if (wings == null)
            {
                wings = gameObject.AddComponent<FlyWings>();
            }

            wings.Bind(this);
            wings.EnsureWings();
        }

        public void BindHead(FlyHeadPose pose)
        {
            headPose = pose;
        }

        public void SetHighLevelCommands(float forward, float turn, float height, float frequency)
        {
            mode = ControlMode.HighLevelGait;
            walkForward = Mathf.Clamp(forward, -1f, 1f);
            turnBias = Mathf.Clamp(turn, -1f, 1f);
            bodyHeightCommand = Mathf.Clamp01(height);
            _frequencyCommand = Mathf.Clamp01(frequency);
            stepFrequency = Mathf.Lerp(0.5f, 4f, _frequencyCommand);
        }

        /// <summary>0–1 pulse; ≥ trigger launches a jump when grounded and off cooldown.</summary>
        public void SetJump(float jump)
        {
            _jumpCommand = Mathf.Clamp01(jump);
        }

        public void SetDirectJointTargets(float[] targets18)
        {
            mode = ControlMode.DirectJoints;
            int count = Mathf.Min(18, targets18.Length);
            for (int i = 0; i < count; i++)
            {
                _jointTargets[i] = Mathf.Clamp(targets18[i], -1f, 1f);
            }
        }

        public void SetProboscisExtension(float normalized)
        {
            _proboscisExtension = Mathf.Clamp01(normalized);
            if (proboscis != null)
            {
                proboscis.SetExtension(_proboscisExtension);
            }
        }

        private void FixedUpdate()
        {
            Tick(Time.fixedDeltaTime);
        }

        /// <summary>Advance gait + locomotion (also callable from EditMode Physics.Simulate loops).</summary>
        public void Tick(float dt)
        {
            if (body == null)
            {
                return;
            }

            if (_jumpCooldownRemaining > 0f)
            {
                _jumpCooldownRemaining = Mathf.Max(0f, _jumpCooldownRemaining - Mathf.Max(0f, dt));
            }

            if (mode == ControlMode.HighLevelGait)
            {
                UpdateGait(dt);
                ApplyLocomotion(dt);
                UpdateHeadScan(dt);
            }
            else
            {
                ApplyDirectTargets();
            }

            _lastEffort = Mathf.Clamp01(
                Mathf.Abs(walkForward) + Mathf.Abs(turnBias) + _proboscisExtension * 0.1f +
                (_airborne ? 0.35f + _frequencyCommand * 0.4f : 0f) + _jumpCommand * 0.25f);
        }

        /// <summary>
        /// While pivoting in place (landmark scan), keep the head leading the body by
        /// about one scan step so the thorax carries the full 360° spin. Walking
        /// returns the head to center.
        /// </summary>
        private void UpdateHeadScan(float dt)
        {
            if (headPose == null)
            {
                return;
            }

            if (Mathf.Abs(walkForward) < headScanForwardMax && Mathf.Abs(turnBias) > 1e-3f)
            {
                float lead = Mathf.Clamp(headScanLeadDegrees, 5f, FlyHeadPose.MaxLookYawDegrees);
                float targetLead = Mathf.Sign(turnBias) * lead;
                float rate = Mathf.Abs(turnBias) * turnSpeed * Mathf.Rad2Deg;
                float next = Mathf.MoveTowards(headPose.LookYaw, targetLead, rate * dt);
                headPose.SetLookYaw(next);
            }
            else if (Mathf.Abs(walkForward) >= headScanForwardMax)
            {
                float centered = Mathf.MoveTowards(headPose.LookYaw, 0f, 90f * dt);
                if (!Mathf.Approximately(centered, headPose.LookYaw))
                {
                    headPose.SetLookYaw(centered);
                }
            }
        }

        private void UpdateGait(float dt)
        {
            _phase = TripodGait.AdvancePhase(_phase, dt, stepFrequency, walkForward);
            var legs = body.Legs;
            if (legs == null)
            {
                return;
            }

            for (int i = 0; i < legs.Length; i++)
            {
                if (legs[i] == null)
                {
                    continue;
                }

                TripodGait.ComputeJointTargets(
                    i,
                    _phase,
                    walkForward,
                    turnBias,
                    bodyHeightCommand,
                    stepAmplitude,
                    out float coxa,
                    out float femur,
                    out float tibia);
                legs[i].SetJointTargets(coxa, femur, tibia);
            }
        }

        private void ApplyLocomotion(float dt)
        {
            if (!body.LocomotionEnabled || body.RootBody == null)
            {
                return;
            }

            Rigidbody rb = body.RootBody;
            rb.WakeUp();

            Vector3 forward = body.transform.forward;
            forward.y = 0f;
            if (forward.sqrMagnitude < 1e-6f)
            {
                forward = Vector3.forward;
            }
            else
            {
                forward.Normalize();
            }

            float standY = body.Balance != null ? body.Balance.TargetHeight : rb.position.y;
            TryStartJump(standY);
            TryAirborneJumpBoost();

            float speed = walkSpeed * (_airborne ? airSpeedMul : 1f);
            Vector3 delta = forward * (walkForward * speed * dt);
            Vector3 start = rb.position;
            if (!_airborne)
            {
                start.y = standY;
            }

            Vector3 next = start + BodyClearance.ClampMove(body.transform, start, rb.rotation, delta);

            if (_airborne)
            {
                IntegrateFlight(dt, standY, ref next);
            }

            rb.MovePosition(next);

            if (Mathf.Abs(turnBias) > 1e-4f)
            {
                float yawDegrees = turnBias * turnSpeed * dt * Mathf.Rad2Deg;
                Quaternion turned = rb.rotation * Quaternion.Euler(0f, yawDegrees, 0f);
                if (BodyClearance.CanRotate(body.transform, next, rb.rotation, turned))
                {
                    rb.MoveRotation(turned);
                }
            }

            if (_airborne)
            {
                rb.linearVelocity = new Vector3(0f, _verticalVel, 0f);
            }
            else
            {
                rb.linearVelocity = Vector3.zero;
            }

            rb.angularVelocity = Vector3.zero;
        }

        private void IntegrateFlight(float dt, float standY, ref Vector3 next)
        {
            float lift = _frequencyCommand;
            float climb = (bodyHeightCommand - 0.5f) * 2f; // -1..1
            float accel = lift * flightLiftAccel - jumpGravity + climb * flightClimbAccel * Mathf.Max(lift, 0.15f);
            _verticalVel += accel * dt;
            // Clamp ascent speed so a flap can't punch through the chamber in one frame.
            float maxUp = JumpTakeoffSpeed * 3f;
            _verticalVel = Mathf.Clamp(_verticalVel, -jumpGravity, maxUp);
            next.y = next.y + _verticalVel * dt;

            float ceilingY = standY + Mathf.Max(jumpImpulseHeight, maxAltitudeAboveStand);
            if (next.y > ceilingY)
            {
                next.y = ceilingY;
                if (_verticalVel > 0f)
                {
                    _verticalVel = 0f;
                }
            }

            if (body.Balance != null)
            {
                body.Balance.HardLockHeight = false;
            }

            // Land only when near the ground plane with insufficient flap / descend intent.
            if (next.y <= standY)
            {
                bool weakLift = lift < landLiftThreshold && bodyHeightCommand <= 0.55f;
                if (weakLift || _verticalVel <= 0f && lift < 0.35f)
                {
                    next.y = standY;
                    Land(standY);
                }
                else
                {
                    // Skim / hold just above stand while flapping hard.
                    next.y = standY + 0.002f;
                    if (_verticalVel < 0f)
                    {
                        _verticalVel = 0f;
                    }
                }
            }
        }

        /// <summary>Vertical speed for a ~jumpImpulseHeight ballistic peak under jumpGravity.</summary>
        private float JumpTakeoffSpeed =>
            Mathf.Sqrt(Mathf.Max(1e-6f, 2f * jumpGravity * Mathf.Max(0.001f, jumpImpulseHeight)));

        private void TryStartJump(float standY)
        {
            if (_airborne || _jumpCommand < jumpTrigger || _jumpCooldownRemaining > 0f)
            {
                return;
            }

            _airborne = true;
            _verticalVel = JumpTakeoffSpeed * Mathf.Clamp01(_jumpCommand);
            _jumpCooldownRemaining = jumpCooldownSeconds;
            _jumpCommand = 0f;
            if (body.Balance != null)
            {
                body.Balance.HardLockHeight = false;
            }

            // Do not force climb height — sustained ascent is Shift flap / E, not J.
            _ = standY;
        }

        private void TryAirborneJumpBoost()
        {
            if (!_airborne || _jumpCommand < jumpTrigger || _jumpCooldownRemaining > 0f)
            {
                return;
            }

            // Another ~1 cm tap while already flying.
            _verticalVel += JumpTakeoffSpeed * Mathf.Clamp01(_jumpCommand);
            _jumpCooldownRemaining = jumpCooldownSeconds;
            _jumpCommand = 0f;
        }

        private void Land(float standY)
        {
            _airborne = false;
            _verticalVel = 0f;
            if (body != null && body.RootBody != null)
            {
                Vector3 p = body.RootBody.position;
                p.y = standY;
                body.RootBody.position = p;
                body.RootBody.linearVelocity = Vector3.zero;
            }

            if (body != null && body.Balance != null)
            {
                body.Balance.HardLockHeight = true;
            }
        }

        private void ApplyDirectTargets()
        {
            var legs = body.Legs;
            if (legs == null)
            {
                return;
            }

            for (int i = 0; i < legs.Length && i < 6; i++)
            {
                int o = i * 3;
                legs[i]?.SetNormalizedTargets(_jointTargets[o], _jointTargets[o + 1], _jointTargets[o + 2]);
            }
        }

        public void ApplyStanding()
        {
            walkForward = 0f;
            turnBias = 0f;
            _phase = 0f;
            _jumpCommand = 0f;
            _frequencyCommand = 0.5f;
            if (_airborne && body != null && body.Balance != null)
            {
                Land(body.Balance.TargetHeight);
            }

            var legs = body != null ? body.Legs : null;
            if (legs == null)
            {
                return;
            }

            for (int i = 0; i < legs.Length; i++)
            {
                legs[i]?.ApplyStandingPose();
            }
        }
    }
}
