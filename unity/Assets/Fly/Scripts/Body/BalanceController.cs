using UnityEngine;

namespace FlySimulation.Fly.Body
{
    /// <summary>
    /// Keeps the fly upright. Altitude is owned by <c>FlyMotorController</c>, which
    /// plants grounded steps on the rigid surface under the body.
    /// </summary>
    public sealed class BalanceController : MonoBehaviour
    {
        [SerializeField] private Rigidbody target;
        [SerializeField] private float uprightStrength = 80f;
        [SerializeField] private float uprightDamping = 12f;
        [SerializeField] private bool enabledBalance = true;

        public bool EnabledBalance
        {
            get => enabledBalance;
            set => enabledBalance = value;
        }

        public void Bind(Rigidbody body)
        {
            target = body;
        }

        public void FixedBalanceUpdate()
        {
            if (!enabledBalance || target == null)
            {
                return;
            }

            Vector3 torque = ComputeUprightTorque(
                target.rotation,
                target.angularVelocity,
                uprightStrength,
                uprightDamping);
            target.AddTorque(torque, ForceMode.Acceleration);
        }

        /// <summary>Pure upright PD used by tests and the runtime controller.</summary>
        public static Vector3 ComputeUprightTorque(
            Quaternion rotation,
            Vector3 angularVelocity,
            float strength,
            float damping)
        {
            Vector3 up = rotation * Vector3.up;
            Vector3 axis = Vector3.Cross(up, Vector3.up);
            if (axis.sqrMagnitude < 1e-8f)
            {
                axis = Vector3.Cross(up, Vector3.forward);
                if (axis.sqrMagnitude < 1e-8f)
                {
                    axis = Vector3.right;
                }
            }

            axis.Normalize();
            float angle = Vector3.Angle(up, Vector3.up) * Mathf.Deg2Rad;
            return axis * (angle * strength) - angularVelocity * damping;
        }
    }
}
