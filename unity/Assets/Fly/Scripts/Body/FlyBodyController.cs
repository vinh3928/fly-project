using FlySimulation.Experiments;
using UnityEngine;

namespace FlySimulation.Fly.Body
{
    /// <summary>
    /// Root rigidbody, center of mass, and body segment references.
    /// </summary>
    [DefaultExecutionOrder(-40)]
    public sealed class FlyBodyController : MonoBehaviour
    {
        /// <summary>Yaw clamp so flower-pad contacts cannot trip physics_unstable.</summary>
        public const float MaxLocomotionYawSpeed = 8f;
        /// <summary>Thorax ground-contact sphere radius (local, at the root origin).</summary>
        public const float GroundRadius = 0.005f;

        /// <summary>
        /// How far the body origin sits above a surface when the lowest foot sole rests on it.
        /// The thorax sphere is only a few millimeters; the legs reach much farther down.
        /// </summary>
        public float StandClearance()
        {
            if (_standClearance > 0f)
            {
                return _standClearance;
            }

            float shell = GroundRadius * Mathf.Max(0.0001f, Mathf.Abs(transform.lossyScale.y));
            float lowestSole = float.PositiveInfinity;
            if (legs != null)
            {
                for (int i = 0; i < legs.Length; i++)
                {
                    Transform foot = legs[i] != null ? legs[i].Foot : null;
                    if (foot == null)
                    {
                        continue;
                    }

                    float sole = foot.position.y - FootSoleRadius(foot);
                    if (sole < lowestSole)
                    {
                        lowestSole = sole;
                    }
                }
            }

            float clearance = float.IsPositiveInfinity(lowestSole)
                ? shell
                : Mathf.Max(shell, transform.position.y - lowestSole);
            if (!float.IsPositiveInfinity(lowestSole))
            {
                _standClearance = clearance;
            }

            return clearance;
        }

        private static float FootSoleRadius(Transform foot)
        {
            var sphere = foot.GetComponent<SphereCollider>();
            if (sphere != null)
            {
                return Mathf.Abs(sphere.radius * foot.lossyScale.y);
            }

            return 0.5f * Mathf.Abs(foot.lossyScale.y);
        }

        /// <summary>Head segment center (local); the eyes sit at its center.</summary>
        public static readonly Vector3 HeadCenter = new Vector3(0f, 0f, 0.01f);

        /// <summary>Head sphere radius; must exceed the eye near-plane corner distance.</summary>
        public const float HeadRadius = 0.0045f;

        /// <summary>Abdomen collision sphere (local); radius = ground radius so it clears the floor.</summary>
        public static readonly Vector3 AbdomenCenter = new Vector3(0f, 0f, -0.012f);

        [SerializeField] private Rigidbody rootBody;
        [SerializeField] private Transform head;
        [SerializeField] private Transform thorax;
        [SerializeField] private Transform abdomen;
        [SerializeField] private LegController[] legs = new LegController[6];
        [SerializeField] private BalanceController balance;
        [SerializeField] private Vector3 centerOfMassOffset = Vector3.zero;
        [SerializeField] private float fallTiltDegrees = 60f;

        public Rigidbody RootBody => rootBody;
        public LegController[] Legs => legs;
        public Transform Head => head;
        public BalanceController Balance => balance;
        public bool HasFallen { get; private set; }
        public bool LocomotionEnabled { get; private set; }

        public Vector3 LinearVelocity => rootBody != null ? rootBody.linearVelocity : Vector3.zero;
        public Vector3 AngularVelocity => rootBody != null ? rootBody.angularVelocity : Vector3.zero;

        /// <summary>
        /// Velocity from position change between physics steps. Locomotion moves the root with
        /// MovePosition and zeroes <see cref="LinearVelocity"/>, so this is the one that drops to
        /// zero when the fly is jammed against a wall.
        /// </summary>
        public Vector3 MeasuredVelocity { get; private set; }

        private Vector3 _lastSampledPosition;
        private bool _hasSampledPosition;
        private float _standClearance = -1f;

        public float TiltDegrees => Vector3.Angle(transform.up, Vector3.up);

        public void BindBalance(BalanceController balanceController)
        {
            balance = balanceController;
            if (balance != null && rootBody != null)
            {
                balance.Bind(rootBody);
            }
        }

        public void Configure(ExperimentConfiguration config)
        {
            transform.localScale = Vector3.one * config.BodyScale;
            LocomotionEnabled = config.LocomotionEnabled;
            EnsureSolidShell();
            if (rootBody != null)
            {
                rootBody.centerOfMass = centerOfMassOffset;
                rootBody.interpolation = RigidbodyInterpolation.Interpolate;
                rootBody.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;

                if (config.LocomotionEnabled)
                {
                    // Phase 2 hybrid: yaw free, pitch/roll locked so the body cannot tip through the floor.
                    rootBody.linearDamping = 0.2f;
                    rootBody.angularDamping = 4f;
                    rootBody.constraints =
                        RigidbodyConstraints.FreezeRotationX |
                        RigidbodyConstraints.FreezeRotationZ;
                    rootBody.useGravity = false; // motor plants Y on the surface under the feet
                }
                else
                {
                    // Phase 1: passive body — freeze rotation under gravity alone.
                    rootBody.linearDamping = 1f;
                    rootBody.angularDamping = 5f;
                    rootBody.constraints = RigidbodyConstraints.FreezeRotation;
                    rootBody.useGravity = true;
                }
            }

            if (balance != null)
            {
                balance.Bind(rootBody);
                balance.EnabledBalance = config.LocomotionEnabled;
            }
        }

        public void ResetPose(Vector3 worldPosition, Quaternion worldRotation)
        {
            HasFallen = false;
            if (rootBody != null)
            {
                rootBody.position = worldPosition;
                rootBody.rotation = worldRotation;
                rootBody.linearVelocity = Vector3.zero;
                rootBody.angularVelocity = Vector3.zero;
                rootBody.Sleep();
            }
            else
            {
                transform.SetPositionAndRotation(worldPosition, worldRotation);
            }

            Physics.SyncTransforms();
            _hasSampledPosition = false;
            _standClearance = -1f;
            MeasuredVelocity = Vector3.zero;

            for (int i = 0; i < legs.Length; i++)
            {
                legs[i]?.ApplyStandingPose();
            }
        }

        /// <summary>
        /// Solid head and abdomen spheres on the root, alongside the thorax ground sphere, so walls
        /// stop the whole body (and the eyes inside the head), not just the thorax. Idempotent.
        /// </summary>
        public void EnsureSolidShell()
        {
            EnsureSphere(HeadCenter, HeadRadius);
            EnsureSphere(AbdomenCenter, GroundRadius);
        }

        private void EnsureSphere(Vector3 center, float radius)
        {
            foreach (var existing in GetComponents<SphereCollider>())
            {
                if (!existing.isTrigger && (existing.center - center).sqrMagnitude < 1e-12f)
                {
                    existing.radius = radius;
                    return;
                }
            }

            var sphere = gameObject.AddComponent<SphereCollider>();
            sphere.center = center;
            sphere.radius = radius;
        }

        private void FixedUpdate()
        {
            StabilizeLocomotionSpin();
            SampleVelocity(Time.fixedDeltaTime);
        }

        /// <summary>
        /// Kill pitch/roll spin and clamp yaw. Static flower/mesh contacts otherwise inject
        /// angular spikes that end the episode (<c>angular_speed_exceeded</c>).
        /// </summary>
        public void StabilizeLocomotionSpin()
        {
            if (!LocomotionEnabled || rootBody == null)
            {
                return;
            }

            Vector3 w = rootBody.angularVelocity;
            w.x = 0f;
            w.z = 0f;
            w.y = Mathf.Clamp(w.y, -MaxLocomotionYawSpeed, MaxLocomotionYawSpeed);
            rootBody.angularVelocity = w;
        }

        /// <summary>Update <see cref="MeasuredVelocity"/>; call once per physics step.</summary>
        public void SampleVelocity(float dt)
        {
            Vector3 position = rootBody != null ? rootBody.position : transform.position;
            MeasuredVelocity = _hasSampledPosition && dt > 0f
                ? (position - _lastSampledPosition) / dt
                : Vector3.zero;
            _lastSampledPosition = position;
            _hasSampledPosition = true;
        }

        public void FixedSensorUpdate()
        {
            if (LocomotionEnabled)
            {
                balance?.FixedBalanceUpdate();
            }

            if (rootBody == null)
            {
                return;
            }

            if (TiltDegrees > fallTiltDegrees)
            {
                HasFallen = true;
            }
        }

        public float HeightAboveGround(LayerMask groundMask)
        {
            Vector3 origin = rootBody != null ? rootBody.position : transform.position;
            if (Physics.Raycast(origin, Vector3.down, out RaycastHit hit, 5f, groundMask))
            {
                return hit.distance;
            }

            return origin.y;
        }

        public float BodyInstability()
        {
            float tilt = TiltDegrees / 180f;
            float spin = AngularVelocity.magnitude / 10f;
            return Mathf.Clamp01(tilt + spin);
        }

        /// <summary>Applies an instantaneous world impulse (Phase 2 disturbance recovery).</summary>
        public void ApplyDisturbanceImpulse(Vector3 worldImpulse)
        {
            if (rootBody == null)
            {
                return;
            }

            rootBody.AddForce(worldImpulse, ForceMode.Impulse);
        }
    }
}
