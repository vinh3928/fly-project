using FlySimulation.Fly.Motors;
using UnityEngine;

namespace FlySimulation.Fly.Body
{
    /// <summary>
    /// Physical wing meshes parented to the fly. Flap when airborne / high frequency.
    /// Creates Left/Right wing pivots under an unscaled Wings mount if missing (live scenes).
    /// </summary>
    public sealed class FlyWings : MonoBehaviour
    {
        public const string MountName = "Wings";
        public const string LeftName = "LeftWing";
        public const string RightName = "RightWing";

        [SerializeField] private FlyMotorController motors;
        [SerializeField] private Transform leftPivot;
        [SerializeField] private Transform rightPivot;
        [SerializeField] private float restDihedralDegrees = 18f;
        [SerializeField] private float flapAmplitudeDegrees = 42f;
        [SerializeField] private float flapHzMin = 8f;
        [SerializeField] private float flapHzMax = 28f;
        [SerializeField] private Vector3 wingScale = new Vector3(0.014f, 0.0006f, 0.008f);

        private float _phase;
        private Material _wingMaterial;

        public Transform LeftPivot => leftPivot;
        public Transform RightPivot => rightPivot;
        public float Phase => _phase;

        public void Bind(FlyMotorController motorController)
        {
            motors = motorController;
        }

        private void Awake()
        {
            EnsureWings();
            if (motors == null)
            {
                motors = GetComponent<FlyMotorController>()
                    ?? GetComponentInParent<FlyMotorController>();
            }
        }

        private void OnDestroy()
        {
            if (_wingMaterial != null)
            {
                SafeDestroy(_wingMaterial);
                _wingMaterial = null;
            }
        }

        private void LateUpdate()
        {
            Tick(Time.deltaTime);
        }

        /// <summary>Advance flap animation (also callable from EditMode tests).</summary>
        public void Tick(float dt)
        {
            EnsureWings();
            if (leftPivot == null || rightPivot == null)
            {
                return;
            }

            float freqCmd = motors != null ? motors.FrequencyCommand : 0.5f;
            bool airborne = motors != null && motors.IsAirborne;
            bool flapping = airborne || freqCmd >= 0.7f;
            float hz = Mathf.Lerp(flapHzMin, flapHzMax, Mathf.Clamp01(freqCmd));
            if (flapping)
            {
                _phase += Mathf.Max(0f, dt) * hz * Mathf.PI * 2f;
            }
            else
            {
                // Ease toward rest pose.
                _phase = Mathf.MoveTowards(_phase, 0f, Mathf.Max(0f, dt) * 8f);
            }

            float flap = flapping ? Mathf.Sin(_phase) * flapAmplitudeDegrees : 0f;
            float dihedral = restDihedralDegrees;
            // Left wing: +X outboard; right wing mirrored.
            leftPivot.localRotation = Quaternion.Euler(0f, 0f, dihedral + flap);
            rightPivot.localRotation = Quaternion.Euler(0f, 0f, -dihedral - flap);
        }

        public void EnsureWings()
        {
            if (leftPivot != null && rightPivot != null)
            {
                return;
            }

            Transform mount = transform.Find(MountName);
            if (mount == null)
            {
                var go = new GameObject(MountName);
                mount = go.transform;
                mount.SetParent(transform, false);
                mount.localPosition = new Vector3(0f, 0.003f, -0.001f);
            }

            leftPivot = EnsureWingPivot(mount, LeftName, isLeft: true);
            rightPivot = EnsureWingPivot(mount, RightName, isLeft: false);
        }

        private Transform EnsureWingPivot(Transform mount, string name, bool isLeft)
        {
            Transform pivot = mount.Find(name);
            if (pivot == null)
            {
                var go = new GameObject(name);
                pivot = go.transform;
                pivot.SetParent(mount, false);
            }

            pivot.localPosition = new Vector3(isLeft ? -0.004f : 0.004f, 0f, 0f);
            pivot.localRotation = Quaternion.Euler(0f, 0f, isLeft ? restDihedralDegrees : -restDihedralDegrees);

            Transform mesh = pivot.Find("Mesh");
            if (mesh == null)
            {
                var cube = GameObject.CreatePrimitive(PrimitiveType.Cube);
                cube.name = "Mesh";
                SafeDestroy(cube.GetComponent<Collider>());
                mesh = cube.transform;
                mesh.SetParent(pivot, false);
                mesh.localPosition = new Vector3(isLeft ? -wingScale.x * 0.45f : wingScale.x * 0.45f, 0f, 0f);
                mesh.localRotation = Quaternion.identity;
                mesh.localScale = wingScale;
                var renderer = cube.GetComponent<MeshRenderer>();
                if (renderer != null)
                {
                    renderer.sharedMaterial = WingMaterial();
                }
            }

            return pivot;
        }


        private static void SafeDestroy(Object obj)
        {
            if (obj == null)
            {
                return;
            }

            if (Application.isPlaying)
            {
                Object.Destroy(obj);
            }
            else
            {
                Object.DestroyImmediate(obj);
            }
        }

        private Material WingMaterial()
        {
            if (_wingMaterial != null)
            {
                return _wingMaterial;
            }

            Shader shader =
                Shader.Find("Universal Render Pipeline/Lit") ??
                Shader.Find("Legacy Shaders/Transparent/Diffuse") ??
                Shader.Find("Standard") ??
                Shader.Find("Diffuse");
            _wingMaterial = new Material(shader);
            var color = new Color(0.55f, 0.72f, 0.85f, 0.55f);
            if (_wingMaterial.HasProperty("_BaseColor"))
            {
                _wingMaterial.SetColor("_BaseColor", color);
            }
            else if (_wingMaterial.HasProperty("_Color"))
            {
                _wingMaterial.SetColor("_Color", color);
            }

            if (_wingMaterial.HasProperty("_Surface"))
            {
                _wingMaterial.SetFloat("_Surface", 1f); // transparent
            }

            return _wingMaterial;
        }
    }
}
