using UnityEngine;

namespace FlySimulation.Fly.DebugViz
{
    /// <summary>
    /// White overhead text above the fly: speech_hear / speech_babble / ground_phrase.
    /// Replaces the legacy place-graph plume/s label.
    /// </summary>
    [DisallowMultipleComponent]
    public sealed class SpeechStatusLabel : MonoBehaviour
    {
        public const string ObjectName = "SpeechStatusLabel";
        public const float DefaultYLift = 0.06f;

        [SerializeField] private Transform flyRoot;
        [SerializeField] private float yLift = DefaultYLift;

        private GameObject _labelRoot;
        private TextMesh _label;
        private string _hear = "";
        private string _babble = "";
        private string _phrase = "";
        private Camera _billboardCam;
        private string _lastRendered = "";
        private int _subscribeProbe;

        public string HearAlphabet => _hear;
        public string BabbleAlphabet => _babble;
        public string GroundPhrase => _phrase;
        public string LabelText => _label != null ? _label.text : "";
        public int LabelRootCount => CountNamedChildren(ObjectName);

        public void Bind(Transform fly)
        {
            flyRoot = fly;
            EnsureLabel();
            RefreshText();
        }

        private void Awake()
        {
            EnsureLabel();
            RefreshText();
        }

        private void OnEnable()
        {
            if (flyRoot == null)
            {
                var body = Object.FindAnyObjectByType<FlySimulation.Fly.Body.FlyBodyController>();
                if (body != null)
                {
                    flyRoot = body.transform;
                }
            }

            TrySubscribeStatus();
            EnsureLabel();
            RefreshText();
        }

        private void OnDisable()
        {
#if UNITY_MLAGENTS
            if (SpeechDebugChannel.Active != null)
            {
                SpeechDebugChannel.Active.StatusUpdated -= OnStatusUpdated;
            }
#endif
        }

        private void OnDestroy()
        {
            // Keep scene-serialized label; only clear runtime refs.
            _labelRoot = null;
            _label = null;
        }

        private void LateUpdate()
        {
            if (_labelRoot == null)
            {
                EnsureLabel();
                if (_labelRoot == null)
                {
                    return;
                }
            }

            Transform root = flyRoot != null ? flyRoot : transform;
            _labelRoot.transform.position = root.position + Vector3.up * yLift;

            if (_billboardCam == null)
            {
                _billboardCam = Camera.main;
            }

            if (_billboardCam != null)
            {
                _labelRoot.transform.rotation = Quaternion.LookRotation(
                    _labelRoot.transform.position - _billboardCam.transform.position);
            }

            // Channel may register after this component enables.
            _subscribeProbe++;
            if (_subscribeProbe % 30 == 0)
            {
                TrySubscribeStatus();
            }
        }

        /// <summary>EditMode / Python-free: set overhead hear / babble / ground phrase.</summary>
        public void SetSpeech(string hear, string babble, string groundPhrase = null)
        {
            string nextHear = hear ?? "";
            string nextBabble = babble ?? "";
            string nextPhrase = groundPhrase ?? _phrase;
            if (nextHear == _hear && nextBabble == _babble && nextPhrase == _phrase && _label != null)
            {
                return;
            }

            _hear = nextHear;
            _babble = nextBabble;
            _phrase = nextPhrase;
            EnsureLabel();
            RefreshText();
        }

        public static string FormatLabel(string hear, string babble, string groundPhrase = "")
        {
            string h = string.IsNullOrEmpty(hear) ? "-" : hear;
            string b = string.IsNullOrEmpty(babble) ? "-" : babble;
            string p = string.IsNullOrEmpty(groundPhrase) ? "-" : groundPhrase;
            return $"speech_hear = {h}\nspeech_babble = {b}\nground_phrase = {p}";
        }

#if UNITY_MLAGENTS
        private bool _statusSubscribed;

        private void TrySubscribeStatus()
        {
            if (_statusSubscribed || SpeechDebugChannel.Active == null)
            {
                return;
            }

            SpeechDebugChannel.Active.StatusUpdated -= OnStatusUpdated;
            SpeechDebugChannel.Active.StatusUpdated += OnStatusUpdated;
            _statusSubscribed = true;
            ApplyFromChannel(SpeechDebugChannel.Active);
        }

        private void OnStatusUpdated()
        {
            if (SpeechDebugChannel.Active != null)
            {
                ApplyFromChannel(SpeechDebugChannel.Active);
            }
        }

        private void ApplyFromChannel(SpeechDebugChannel channel)
        {
            if (channel == null)
            {
                return;
            }

            SetSpeech(channel.LastHearAlphabet, channel.LastBabbleAlphabet, channel.LastGroundPhrase);
        }
#else
        private void TrySubscribeStatus()
        {
        }
#endif

        private void RefreshText()
        {
            if (_label == null)
            {
                return;
            }

            string next = FormatLabel(_hear, _babble, _phrase);
            if (next == _lastRendered)
            {
                return;
            }

            _lastRendered = next;
            _label.text = next;
            if (_labelRoot != null && !_labelRoot.activeSelf)
            {
                _labelRoot.SetActive(true);
            }
        }

        private void EnsureLabel()
        {
            if (_labelRoot != null && _label != null)
            {
                CullDuplicateLabelRoots(_labelRoot);
                ApplyDebugLayer(_labelRoot);
                return;
            }

            Transform existing = transform.Find(ObjectName);
            if (existing != null)
            {
                _labelRoot = existing.gameObject;
                _label = _labelRoot.GetComponentInChildren<TextMesh>(true);
                if (_label == null)
                {
                    var labelGo = new GameObject("Label");
                    labelGo.transform.SetParent(_labelRoot.transform, false);
                    _label = labelGo.AddComponent<TextMesh>();
                    ConfigureTextMesh(_label);
                }

                CullDuplicateLabelRoots(_labelRoot);
                ApplyDebugLayer(_labelRoot);
                _labelRoot.SetActive(true);
                return;
            }

            _labelRoot = new GameObject(ObjectName);
            _labelRoot.transform.SetParent(transform, false);
            // Don't persist play-mode clones into Chamber.unity beside the component.
            _labelRoot.hideFlags = HideFlags.DontSave;
            ApplyDebugLayer(_labelRoot);
            var fresh = new GameObject("Label");
            fresh.hideFlags = HideFlags.DontSave;
            fresh.transform.SetParent(_labelRoot.transform, false);
            ApplyDebugLayer(fresh);
            _label = fresh.AddComponent<TextMesh>();
            ConfigureTextMesh(_label);
            _labelRoot.SetActive(true);
        }

        private static void ConfigureTextMesh(TextMesh mesh)
        {
            mesh.characterSize = 0.03f;
            mesh.fontSize = 48;
            mesh.anchor = TextAnchor.LowerCenter;
            mesh.alignment = TextAlignment.Center;
            mesh.color = Color.white;
        }

        private void CullDuplicateLabelRoots(GameObject keep)
        {
            for (int i = transform.childCount - 1; i >= 0; i--)
            {
                Transform child = transform.GetChild(i);
                if (child == null || child.name != ObjectName || child.gameObject == keep)
                {
                    continue;
                }

                if (Application.isPlaying)
                {
                    Object.Destroy(child.gameObject);
                }
                else
                {
                    Object.DestroyImmediate(child.gameObject);
                }
            }
        }

        private int CountNamedChildren(string name)
        {
            int count = 0;
            for (int i = 0; i < transform.childCount; i++)
            {
                if (transform.GetChild(i).name == name)
                {
                    count++;
                }
            }

            return count;
        }

        private void ApplyDebugLayer(GameObject go)
        {
            int layer = flyRoot != null
                ? flyRoot.gameObject.layer
                : FlySimulation.Fly.Sensors.FlyEyeCamera.SelfLayer;
            go.layer = layer;
            foreach (Transform child in go.transform)
            {
                child.gameObject.layer = layer;
            }
        }
    }
}
