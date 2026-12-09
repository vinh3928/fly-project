using FlySimulation.Environment;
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
        [Tooltip("Vertical accel from full wingbeat frequency (m/s^2). ~cancel gravity near lift 0.9.")]
        [SerializeField] private float flightLiftAccel = 6.0f;
        [Tooltip("Climb/descend scale from height channel around 0.5.")]
        [SerializeField] private float flightClimbAccel = 3.0f;
        [Tooltip("Land when near ground if frequency is below this and height ≤ 0.55.")]
        [SerializeField] private float landLiftThreshold = 0.55f;
        [Tooltip("Meters of altitude gained per +0.5 on the height channel while flying (no hard ceiling).")]
        [SerializeField] private float maxAltitudeAboveStand = 0.18f;
        [Tooltip("Extra ballistic height per airborne J while flapping hard (meters).")]
        [SerializeField] private float airborneFlapJumpBoostHeight = 0.05f;
        [Tooltip("Ballistic drop height used for K dive (meters). Larger than J hop.")]
        [SerializeField] private float diveBoostHeight = 0.14f;
        [Tooltip("After K, ignore plane-seek this long so flap cannot cancel the fall.")]
        [SerializeField] private float diveCoastSeconds = 0.45f;
        [Tooltip("How hard flapping seeks the height-channel flight plane (P gain).")]
        [SerializeField] private float flightPlaneSeek = 18f;
        [Tooltip("Vertical damping while flapping toward the flight plane (D gain). Stops bounce.")]
        [SerializeField] private float flightPlaneDamp = 12f;

        private float _phase;
        private readonly float[] _jointTargets = new float[18];
        private float _proboscisExtension;
        private float _lastEffort;
        private float _jumpCommand;
        private float _diveCommand;
        private float _frequencyCommand = 0.5f;
        private float _verticalVel;
        private bool _airborne;
        private float _jumpCooldownRemaining;
        private float _diveCooldownRemaining;
        private float _diveCoastRemaining;

        public float LastMotorEffort => _lastEffort;
        public ControlMode Mode => mode;
        public float WalkForward => walkForward;
        public float TurnBias => turnBias;
        public float GaitPhase => _phase;
        public bool IsAirborne => _airborne;
        /// <summary>
        /// True when paying flight/wing energy: airborne, or commanding a flight-height
        /// flap (height &gt; 0.55 with lift above the land threshold).
        /// </summary>
        public bool IsUsingWings =>
            _airborne
            || (_frequencyCommand >= landLiftThreshold && bodyHeightCommand > 0.55f);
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
            // Height may exceed 1 while teaching climb planes (Shift+J); gait code clamps locally.
            bodyHeightCommand = Mathf.Max(0f, height);
            _frequencyCommand = Mathf.Clamp01(frequency);
            stepFrequency = Mathf.Lerp(0.5f, 4f, _frequencyCommand);
        }

        /// <summary>0–1 pulse; ≥ trigger launches a jump when grounded and off cooldown.</summary>
        public void SetJump(float jump)
        {
            _jumpCommand = Mathf.Clamp01(jump);
        }

        /// <summary>0–1 pulse; ≥ trigger dives while airborne (opposite of jump boost).</summary>
        public void SetDive(float dive)
        {
            _diveCommand = Mathf.Clamp01(dive);
        }

        /// <summary>Pending dive strength (tests / teleop diagnostics).</summary>
        public float DiveCommand => _diveCommand;
        /// <summary>True while K-dive coast suppresses plane-seek (forced fall).</summary>
        public bool IsDiveCoasting => _diveCoastRemaining > 0f;

        /// <summary>
        /// Height-channel value that seeks the fly's current altitude (for Shift hover re-anchor).
        /// Prevents a leftover sky-high teach height from forcing continuous climb.
        /// </summary>
        public float HeightCommandForCurrentAltitude()
        {
            if (body == null || body.RootBody == null)
            {
                return bodyHeightCommand;
            }

            Vector3 pos = body.RootBody.position;
            float floorY = pos.y;
            if (TrySampleFlightFloorY(pos, out float groundY))
            {
                floorY = groundY;
            }

            float above = Mathf.Max(0f, pos.y - floorY);
            float lowPlane = Mathf.Max(jumpImpulseHeight * 2f, 0.025f);
            float planeT = Mathf.Max(0f, (above - lowPlane) / Mathf.Max(0.01f, maxAltitudeAboveStand));
            return 0.5f + planeT * 0.5f;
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

            if (_diveCooldownRemaining > 0f)
            {
                _diveCooldownRemaining = Mathf.Max(0f, _diveCooldownRemaining - Mathf.Max(0f, dt));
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

            bool flightEffort = IsUsingWings;
            _lastEffort = Mathf.Clamp01(
                Mathf.Abs(walkForward) + Mathf.Abs(turnBias) + _proboscisExtension * 0.1f +
                (flightEffort ? 0.35f + _frequencyCommand * 0.4f : 0f) + _jumpCommand * 0.25f);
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

            float standY = rb.position.y;
            TryStartJump(standY);
            TryAirborneJumpBoost();

            float speed = walkSpeed * (_airborne ? airSpeedMul : 1f);
            Vector3 delta = forward * (walkForward * speed * dt);
            Vector3 start = rb.position;
            if (!_airborne)
            {
                // Plant on the rigid surface under the body (ground, flower, chamber).
                if (TrySampleStandHeight(start, out float surfaceStandY))
                {
                    standY = surfaceStandY;
                    start.y = standY;
                }
            }

            Vector3 next = start + BodyClearance.ClampMove(body.transform, start, rb.rotation, delta);

            if (_airborne)
            {
                float flightFloorY = standY;
                if (TrySampleFlightFloorY(start, out float floorY))
                {
                    flightFloorY = floorY;
                }

                float velBeforeDive = _verticalVel;
                IntegrateFlight(dt, flightFloorY, ref next);
                // Dive after plane-seek so teleop K is not eaten by PD damp in the same tick.
                TryAirborneDiveBoost();
                if (_verticalVel < velBeforeDive)
                {
                    next.y += (_verticalVel - velBeforeDive) * dt;
                    if (next.y <= flightFloorY)
                    {
                        next.y = flightFloorY;
                        Land(flightFloorY);
                    }
                }

                TryPerchOnSugarPad(ref next);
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
            body.StabilizeLocomotionSpin();
        }

        /// <summary>Body origin above the contacted surface so the feet, not the thorax sphere, meet it.</summary>
        private float SurfaceClearance()
        {
            return body != null ? body.StandClearance() : FlyBodyController.GroundRadius;
        }

        /// <summary>True for colliders on the fly. A downward ray otherwise hits the body shell and the stand climbs every tick.</summary>
        private bool IsFlyCollider(Collider col)
        {
            if (col == null || body == null)
            {
                return false;
            }

            Transform hit = col.transform;
            Transform root = body.transform;
            return hit == root || hit.IsChildOf(root);
        }

        /// <summary>Body-center stand height on the nearest rigid surface under <paramref name="position"/>.</summary>
        private bool TrySampleStandHeight(Vector3 position, out float standY)
        {
            standY = position.y;
            Vector3 origin = position + Vector3.up * 0.04f;
            RaycastHit[] hits = Physics.RaycastAll(
                origin,
                Vector3.down,
                0.35f,
                Physics.DefaultRaycastLayers,
                QueryTriggerInteraction.Ignore);
            float bestDistance = float.MaxValue;
            bool found = false;
            for (int i = 0; i < hits.Length; i++)
            {
                RaycastHit hit = hits[i];
                if (IsFlyCollider(hit.collider) || hit.normal.y < 0.35f)
                {
                    continue;
                }

                if (hit.distance < bestDistance)
                {
                    bestDistance = hit.distance;
                    standY = hit.point.y + SurfaceClearance();
                    found = true;
                }
            }

            return found;
        }

        /// <summary>Lowest walkable rigid surface under the fly (meadow, chamber, flower).</summary>
        private bool TrySampleFlightFloorY(Vector3 position, out float floorStandY)
        {
            floorStandY = position.y;
            Vector3 origin = position + Vector3.up * 0.05f;
            RaycastHit[] hits = Physics.RaycastAll(
                origin,
                Vector3.down,
                80f,
                Physics.DefaultRaycastLayers,
                QueryTriggerInteraction.Ignore);
            float bestDistance = -1f;
            for (int i = 0; i < hits.Length; i++)
            {
                RaycastHit hit = hits[i];
                if (IsFlyCollider(hit.collider) || hit.normal.y < 0.35f)
                {
                    continue;
                }

                if (hit.distance > bestDistance)
                {
                    bestDistance = hit.distance;
                    floorStandY = hit.point.y + SurfaceClearance();
                }
            }

            return bestDistance >= 0f;
        }

        /// <summary>
        /// Settle onto a sugar nectar pad when descending onto it so feeding is stable
        /// (no flight-plane vs collider fight).
        /// </summary>
        private void TryPerchOnSugarPad(ref Vector3 next)
        {
            if (_verticalVel > 0.2f)
            {
                return;
            }

            Vector3 origin = next + Vector3.up * 0.02f;
            RaycastHit[] hits = Physics.RaycastAll(
                origin,
                Vector3.down,
                0.06f,
                Physics.DefaultRaycastLayers,
                QueryTriggerInteraction.Ignore);
            RaycastHit hit = default;
            bool found = false;
            float bestDistance = float.MaxValue;
            for (int i = 0; i < hits.Length; i++)
            {
                if (IsFlyCollider(hits[i].collider) || hits[i].distance >= bestDistance)
                {
                    continue;
                }

                bestDistance = hits[i].distance;
                hit = hits[i];
                found = true;
            }

            if (!found)
            {
                return;
            }

            var surface = hit.collider != null ? hit.collider.GetComponent<SurfaceChemistry>() : null;
            if (surface == null || surface.Channels.Sugar < 0.2f)
            {
                return;
            }

            if (hit.normal.y < 0.5f)
            {
                return;
            }

            float padStandY = hit.point.y + SurfaceClearance();
            if (next.y > padStandY + 0.025f)
            {
                return;
            }

            next.y = padStandY;
            Land(padStandY);
        }

        private void IntegrateFlight(float dt, float standY, ref Vector3 next)
        {
            float lift = _frequencyCommand;
            if (_diveCoastRemaining > 0f)
            {
                // K dive coast: gravity only — Shift flap / plane-seek must not cancel the fall.
                _diveCoastRemaining = Mathf.Max(0f, _diveCoastRemaining - Mathf.Max(0f, dt));
                _verticalVel += -jumpGravity * 1.4f * dt;
                _verticalVel = Mathf.Clamp(_verticalVel, -jumpGravity * 1.6f, JumpTakeoffSpeed);
                next.y += _verticalVel * dt;

                FinishFlightAltitude(standY, lift, ref next, forceLand: true);
                return;
            }

            // Keep climb bias bounded; unbounded altitude comes from plane seek + height>1.
            // Climb/descend bias scales with actual flap — zero lift ⇒ gravity only
            // (do not floor at 0.15; that caused phantom ascent with idle wings).
            //
            // Walk/jump height (≤0.5): ballistic hop only — do not let walk flap
            // plane-seek upward every tick after J (that was the endless climb).
            // Intentional flight needs height > 0.5 (hover/climb/teach).
            bool intentionalFlight = bodyHeightCommand > 0.5f + 1e-4f;
            float liftThrust = intentionalFlight
                ? lift
                : Mathf.Min(lift, landLiftThreshold * 0.85f);
            float climb = Mathf.Clamp((bodyHeightCommand - 0.5f) * 2f, -1f, 1f);
            float accel = liftThrust * flightLiftAccel - jumpGravity
                + climb * flightClimbAccel * liftThrust;

            // Height channel picks a flight plane (0.5 → low hover; each +0.5 ≈ maxAltitudeAboveStand).
            // PD seek (P + vertical damp) so Shift hover levels off instead of bouncing.
            float planeT = Mathf.Max(0f, (bodyHeightCommand - 0.5f) / 0.5f);
            float lowPlane = Mathf.Max(jumpImpulseHeight * 2f, 0.025f);
            float targetAboveStand = lowPlane + planeT * Mathf.Max(0.01f, maxAltitudeAboveStand);
            float targetY = standY + targetAboveStand;
            float err = targetY - next.y;
            if (lift >= landLiftThreshold)
            {
                float flap = Mathf.Max(lift, 0.35f);
                // Hop/descend (height≤0.5): only pull downward / damp — never pump up after jump.
                if (intentionalFlight || err < 0f)
                {
                    accel += err * flightPlaneSeek * flap;
                }

                accel -= _verticalVel * flightPlaneDamp * flap;
            }

            _verticalVel += accel * dt;
            float climbIntent = intentionalFlight ? Mathf.Clamp01(planeT) : 0f;
            float maxUp = JumpTakeoffSpeed * Mathf.Lerp(4f, 14f, climbIntent);
            // Allow faster ascent when chasing a plane above the first step.
            if (intentionalFlight && planeT > 1f)
            {
                maxUp = JumpTakeoffSpeed * 14f;
            }

            // Low height channel (mind/route descend): allow a faster drop without dive.
            float maxDown = bodyHeightCommand < 0.4f ? jumpGravity * 1.6f : jumpGravity;
            _verticalVel = Mathf.Clamp(_verticalVel, -maxDown, maxUp);

            // Soft lock once on-plane: kill residual bobble while flapping.
            if (intentionalFlight
                && lift >= landLiftThreshold
                && Mathf.Abs(err) < 0.008f
                && Mathf.Abs(_verticalVel) < 0.12f)
            {
                _verticalVel *= 0.35f;
                if (Mathf.Abs(_verticalVel) < 0.02f)
                {
                    _verticalVel = 0f;
                    next.y = targetY;
                }
            }

            next.y = next.y + _verticalVel * dt;

            FinishFlightAltitude(standY, lift, ref next, forceLand: false);
        }

        private void FinishFlightAltitude(float standY, float lift, ref Vector3 next, bool forceLand)
        {
            // Land when near the ground with weak flap, explicit descend, or dive coast.
            if (next.y > standY)
            {
                return;
            }

            bool weakLift = lift < landLiftThreshold && bodyHeightCommand <= 0.55f;
            bool descendLand = bodyHeightCommand < 0.4f && _verticalVel <= 0.15f;
            // Walk/jump height: land on contact — walk flap must not skim after a hop.
            bool hopLand = bodyHeightCommand <= 0.5f + 1e-4f;
            if (forceLand || weakLift || descendLand || hopLand
                || _verticalVel <= 0f && lift < 0.35f)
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

            // Do not force climb height — sustained ascent is Shift flap / E, not J.
            _ = standY;
        }

        private void TryAirborneJumpBoost()
        {
            if (!_airborne || _jumpCommand < jumpTrigger || _jumpCooldownRemaining > 0f)
            {
                return;
            }

            // Ground-style hops stay ~1 cm; flapping hard makes each J a climb step (~3 cm).
            float boostHeight = jumpImpulseHeight;
            if (_frequencyCommand >= landLiftThreshold)
            {
                boostHeight = Mathf.Max(jumpImpulseHeight, airborneFlapJumpBoostHeight);
            }

            float boost = Mathf.Sqrt(Mathf.Max(1e-6f, 2f * jumpGravity * boostHeight))
                * Mathf.Clamp01(_jumpCommand);
            _verticalVel = Mathf.Max(_verticalVel, 0f) + boost;
            _jumpCooldownRemaining = jumpCooldownSeconds;
            _jumpCommand = 0f;
            _diveCommand = 0f;
        }

        private void TryAirborneDiveBoost()
        {
            if (_diveCommand < jumpTrigger)
            {
                return;
            }

            // Drop a failed/grounded pulse so sticky teleop cannot latch forever.
            if (!_airborne)
            {
                _diveCommand = 0f;
                return;
            }

            // Separate cooldown from J — shared jump cooldown made K feel dead after climb taps.
            if (_diveCooldownRemaining > 0f)
            {
                return;
            }

            // Hard drop: stronger than a J hop, then coast without plane-seek.
            float boostHeight = Mathf.Max(diveBoostHeight, airborneFlapJumpBoostHeight);
            float boost = Mathf.Sqrt(Mathf.Max(1e-6f, 2f * jumpGravity * boostHeight))
                * Mathf.Clamp01(_diveCommand);
            float minDown = JumpTakeoffSpeed * 8f;
            _verticalVel = Mathf.Min(_verticalVel, 0f) - Mathf.Max(boost, minDown);
            _diveCoastRemaining = Mathf.Max(_diveCoastRemaining, diveCoastSeconds);
            _diveCooldownRemaining = jumpCooldownSeconds;
            _diveCommand = 0f;
            _jumpCommand = 0f;
        }

        private void Land(float standY)
        {
            _airborne = false;
            _verticalVel = 0f;
            _diveCoastRemaining = 0f;
            if (body != null && body.RootBody != null)
            {
                Vector3 p = body.RootBody.position;
                p.y = standY;
                body.RootBody.position = p;
                body.RootBody.linearVelocity = Vector3.zero;
                body.RootBody.angularVelocity = Vector3.zero;
            }

            body?.StabilizeLocomotionSpin();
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
            _diveCommand = 0f;
            _diveCooldownRemaining = 0f;
            _diveCoastRemaining = 0f;
            _frequencyCommand = 0.5f;
            if (_airborne && body != null && body.RootBody != null)
            {
                float stand = body.RootBody.position.y;
                if (TrySampleFlightFloorY(body.RootBody.position, out float floorY))
                {
                    stand = floorY;
                }

                Land(stand);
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
