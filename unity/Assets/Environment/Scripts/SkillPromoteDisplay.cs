using FlySimulation.Fly.Body;
using FlySimulation.Fly.Motors;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.UI;
#if UNITY_MLAGENTS
using FlySimulation.Fly.Brain;
using FlySimulation.Fly.DebugViz;
#endif

namespace FlySimulation.Environment
{
    /// <summary>
    /// Display 4: fly-centered review cam + promote queue panel
    /// (Accept / Test / Ask LLM / Refuse / Record demo). World freezes only while
    /// the user is viewing Display 4 for HITL categorization. Away from Display 4,
    /// the sim keeps running and Ask LLM auto-fires immediately with no motion
    /// interrupt. Manual Ask LLM thaws <c>timeScale</c> (SideChannels need
    /// FixedUpdate) while keeping the fly locked until Python SHOWs/HIDEs again.
    /// Record demo: Father teleop (WASD/arrows + Space) → Python auto-promotes.
    /// </summary>
    [DisallowMultipleComponent]
    [RequireComponent(typeof(Camera))]
    // Run before FlyMotorController FixedUpdate so teleop SetDive/SetJump land before Tick.
    [DefaultExecutionOrder(-80)]
    public sealed class SkillPromoteDisplay : MonoBehaviour
    {
        public const string ObjectName = "SkillPromoteDisplay";
        public const int TargetDisplayIndex = 3; // Unity Display 4
        public const KeyCode TestKey = KeyCode.T;
        public const KeyCode DemoRecordKey = KeyCode.R;
        public const KeyCode DemoJumpKey = KeyCode.J;
        /// <summary>Airborne dive — opposite of J (step plane down + downward pulse).</summary>
        public const KeyCode DemoDiveKey = KeyCode.K;
        /// <summary>Wingbeat / lift while teaching flight (hold).</summary>
        public const KeyCode DemoFlapKey = KeyCode.LeftShift;
        /// <summary>Climb while teaching flight (R is Record — use E).</summary>
        public const KeyCode DemoClimbKey = KeyCode.E;
        /// <summary>Descend while teaching flight.</summary>
        public const KeyCode DemoDescendKey = KeyCode.Q;
        public const int DemoGoalDim = 6;

        /// <summary>Always-on Display 4 key legend (teleop + HITL).</summary>
        public const string CommandLegendText =
            "Commands\n" +
            "R          Record / Stop demo\n" +
            "T          Test motors\n" +
            "WASD/arrows  Steer\n" +
            "C / Ctrl   Crouch\n" +
            "J          Takeoff / Shift+J climb plane\n" +
            "K          Fall / dive (cuts flap; hold OK)\n" +
            "Shift      Flap / hover (re-anchors altitude)\n" +
            "E / Q      Climb / descend (Q no Shift OK)\n" +
            "Space      Proboscis";

        [SerializeField] private Transform target;
        // Portrait framing locked in the fly's local frame (not animated mesh bounds).
        [SerializeField] private Vector3 localOffset = new Vector3(0f, 0.035f, -0.14f);
        [SerializeField] private Vector3 lookAtOffset = new Vector3(0f, 0.012f, 0f);
        [SerializeField] private float fieldOfView = 40f;
        [SerializeField] private float positionLerp = 22f;
        [SerializeField] private bool activateDisplay4 = true;
        [SerializeField] private float motorTestSeconds = 2.5f;
        [Tooltip("Max teleop samples buffered for one demo (~20s at 20 Hz).")]
        [SerializeField] private int demoMaxSamples = 400;
        [Tooltip("Seconds away from Display 4 before auto Ask LLM. 0 = immediate.")]
        [SerializeField] private float autoJudgeAwaySeconds = 0f;
        [SerializeField] private Color panelColor = new Color(0.07f, 0.09f, 0.12f, 0.94f);
        [SerializeField] private Color textColor = new Color(0.92f, 0.94f, 0.88f, 1f);
        [SerializeField] private Color accentColor = new Color(0.7f, 0.85f, 0.55f, 1f);

        private Camera _camera;
        private Canvas _canvas;
        private GameObject _hudRoot;
        private Text _hudText;
        private GameObject _legendRoot;
        private Text _legendText;
        private GameObject _panelRoot;
        private Text _title;
        private Text _meta;
        private Text _detail;
        private InputField _nameInput;
        private Button _accept;
        private Button _askLlm;
        private Button _refuse;
        private Button _test;
        private Button _recordDemo;
        private Button _stopDemo;
        private bool _visible;
        private bool _displayActivated;
        private bool _reviewFrozen;
        private bool _awaitingLlmJudge;
        private bool _lockMotionForJudge;
        private bool _allowLlm = true;
        private bool _lastViewingReported;
        private bool _hasViewingReport;
        private float _awaySeconds;
        private float _savedTimeScale = 1f;
        private int _pendingRequestId;
        private float _motorTestRemaining;
        private FlyMotorController _motors;
        private bool _demoRecording;
        private readonly System.Collections.Generic.List<float> _demoSamples =
            new System.Collections.Generic.List<float>(2048);
        private int _demoRequestId;
        private string _lastDemoAckName = "";
        private float _demoPlaybackGrace;
        /// <summary>Sticky climb height while recording a fly lesson (E/Q).</summary>
        private float _demoTeachHeight = 0.55f;
        /// <summary>Soft cap so E / Shift+J cannot leave a sky target that forces endless climb.</summary>
        public const float DemoTeachHeightMax = 2.5f;
        private bool _flapWasHeld;
        // Sampled in Update (Input is per-frame); applied in FixedUpdate.
        private float _teleopForward;
        private float _teleopTurn;
        private float _teleopHeight = 0.55f;
        private float _teleopFrequency = 0.45f;
        private float _teleopProboscis;
        private bool _teleopJumpPulse;
        private bool _teleopDivePulse;
        /// <summary>Unscaled time until Shift flap is forced off after K (so plane-seek cannot cancel the fall).</summary>
        private float _diveFlapSuppressUntil;

#if UNITY_MLAGENTS
        private SkillPromoteDebugChannel _channel;
#endif

        public bool IsVisible => _visible;
        public bool IsAwaitingLlmJudge => _awaitingLlmJudge;
        public bool IsDemoRecording => _demoRecording;
        public int DemoSampleCount => _demoSamples.Count / DemoGoalDim;
        public string TitleText => _title != null ? _title.text : "";
        public string MetaText => _meta != null ? _meta.text : "";
        public string NameFieldText => _nameInput != null ? _nameInput.text : "";
        public string LastDemoAckName => _lastDemoAckName;
        public string LegendText => _legendText != null ? _legendText.text : "";
        public Camera Camera => _camera != null ? _camera : (_camera = GetComponent<Camera>());

        /// <summary>
        /// Chamber.unity may predate Display 4 — create the chase cam at play if missing.
        /// </summary>
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void BootstrapAfterSceneLoad()
        {
            EnsureInScene();
        }

        /// <summary>Find-or-create Display 4 fly camera + promote UI host.</summary>
        public static SkillPromoteDisplay EnsureInScene(Transform fly = null)
        {
            var existing = Object.FindAnyObjectByType<SkillPromoteDisplay>();
            if (existing != null)
            {
                if (fly != null)
                {
                    existing.Bind(fly);
                }

                Place(existing.Camera, existing.fieldOfView);
                return existing;
            }

            var named = GameObject.Find(ObjectName);
            GameObject go = named != null ? named : new GameObject(ObjectName);
            var cam = go.GetComponent<Camera>() ?? go.AddComponent<Camera>();
            var display = go.GetComponent<SkillPromoteDisplay>() ?? go.AddComponent<SkillPromoteDisplay>();
            if (fly != null)
            {
                display.Bind(fly);
            }
            else
            {
                display.ResolveTarget();
            }

            Place(cam, display.fieldOfView);
            return display;
        }

        private void Awake()
        {
            _camera = GetComponent<Camera>();
            Place(_camera, fieldOfView);
            EnsureEventSystem();
            EnsureUi();
            TryActivateDisplay4();
            ResolveTarget();
            SnapToTarget();
            Hide();
        }

        private void OnEnable()
        {
            Place(Camera, fieldOfView);
            EnsureEventSystem();
            EnsureUi();
            TryActivateDisplay4();
            ResolveTarget();
#if UNITY_MLAGENTS
            EnsureChannel();
            if (_channel != null)
            {
                _channel.ShowReceived += OnShow;
                _channel.HideReceived += OnHide;
                _channel.DemoAckReceived += OnDemoAck;
                if (_channel.IsVisible)
                {
                    OnShow();
                }
            }
#endif
        }

        private void OnDisable()
        {
            if (_demoRecording)
            {
                StopDemoRecording(sendSamples: false);
            }
#if UNITY_MLAGENTS
            if (_channel != null)
            {
                _channel.ShowReceived -= OnShow;
                _channel.HideReceived -= OnHide;
                _channel.DemoAckReceived -= OnDemoAck;
                _channel = null;
            }
#endif
        }

        private void Update()
        {
            if (!_demoRecording && Input.GetKeyDown(TestKey))
            {
                RunMotorTest();
            }

            if (Input.GetKeyDown(DemoRecordKey))
            {
                if (_demoRecording)
                {
                    StopDemoRecording(sendSamples: true);
                }
                else
                {
                    StartDemoRecording();
                }
            }

            if (_demoPlaybackGrace > 0f)
            {
                _demoPlaybackGrace = Mathf.Max(0f, _demoPlaybackGrace - Time.unscaledDeltaTime);
            }

            if (_demoRecording)
            {
                // Input must be read in Update — FixedUpdate misses held/edge keys
                // (and UI focus can zero GetAxisRaw). Cache here, apply in FixedUpdate.
                SampleDemoTeleopInput();
            }

            TickMotorTest(Time.unscaledDeltaTime);
            TickAwayAutoJudge(Time.unscaledDeltaTime);
            RefreshHud();
            RefreshDemoButtons();
        }

        private void FixedUpdate()
        {
            if (!_demoRecording)
            {
                return;
            }

            ApplyDemoTeleop();
        }

        /// <summary>
        /// True when the Editor Game view is on Display 4, or a physical Display 4
        /// is active in a player build. Otherwise the user is "away".
        /// </summary>
        public static bool IsUserViewingDisplay4()
        {
#if UNITY_EDITOR
            // 0 = Display 1 … 3 = Display 4 (Game view Display dropdown).
            return Display.activeEditorGameViewTarget == TargetDisplayIndex;
#else
            return Display.displays.Length > TargetDisplayIndex;
#endif
        }

        private void TickAwayAutoJudge(float dt)
        {
            if (!_visible || _awaitingLlmJudge || !_allowLlm)
            {
                _awaySeconds = 0f;
                return;
            }

            bool viewing = IsUserViewingDisplay4();
            ReportViewingIfChanged(viewing);
            if (viewing)
            {
                _awaySeconds = 0f;
                // User arrived on Display 4 — freeze for HITL review if not already.
                // Skip while demo auto-playback grace is active (Python needs to drive jump).
                if (!_reviewFrozen && _motorTestRemaining <= 0f && _demoPlaybackGrace <= 0f
                    && !_demoRecording)
                {
                    SetReviewFrozen(true);
                }

                return;
            }

            // Away from Display 4: keep sim running and auto Ask LLM (default: immediate).
            if (_reviewFrozen)
            {
                SetReviewFrozen(false);
            }

            _awaySeconds += Mathf.Max(0f, dt);
            float grace = Mathf.Max(0f, autoJudgeAwaySeconds);
            if (_awaySeconds >= grace)
            {
                if (_title != null)
                {
                    _title.text = "Away → Ask LLM judge…";
                }

                // Do not freeze / suspend motors — only HITL on Display 4 stops the fly.
                SubmitAskLlm(lockMotion: false);
            }
        }

        private void ReportViewingIfChanged(bool viewing)
        {
            if (_hasViewingReport && viewing == _lastViewingReported)
            {
                return;
            }

            _hasViewingReport = true;
            _lastViewingReported = viewing;
#if UNITY_MLAGENTS
            EnsureChannel();
            if (_channel != null)
            {
                _channel.SendViewing(_pendingRequestId, viewing);
            }
#endif
        }

        private void LateUpdate()
        {
            // Keep camera on Display 4 even while review freezes timeScale.
            Place(Camera, fieldOfView);
            if (target == null)
            {
                ResolveTarget();
                if (target == null)
                {
                    return;
                }
            }

            // Hard-snap every frame to the body local frame so gait/jump/mesh
            // bounds cannot drag the portrait down or off-center.
            SnapToTarget();
        }

        private void OnDestroy()
        {
            if (_reviewFrozen)
            {
                SetReviewFrozen(false);
            }
        }

#if UNITY_MLAGENTS
        private void EnsureChannel()
        {
            if (_channel != null)
            {
                return;
            }

            try
            {
                _channel = SkillPromoteDebugChannel.Register();
            }
            catch (System.Exception)
            {
                _channel = new SkillPromoteDebugChannel();
            }
        }

        private void OnShow()
        {
            if (_channel == null)
            {
                return;
            }

            Show(
                _channel.LastRequestId,
                _channel.QueueCount,
                _channel.SkillId,
                _channel.SkillName,
                _channel.Tags,
                _channel.Score,
                _channel.StepsCount,
                _channel.SuggestedName,
                _channel.AllowLlm);
        }

        private void OnHide()
        {
            Hide();
        }
#endif

        /// <summary>EditMode helper without SideChannel.</summary>
        public void ShowForTests(
            int requestId,
            int queueCount,
            string skillId,
            string name,
            string tags,
            string score,
            string stepsCount,
            string suggestedName = "",
            bool allowLlm = true)
        {
            Show(requestId, queueCount, skillId, name, tags, score, stepsCount, suggestedName, allowLlm);
        }

        public void Show(
            int requestId,
            int queueCount,
            string skillId,
            string name,
            string tags,
            string score,
            string stepsCount,
            string suggestedName,
            bool allowLlm)
        {
            EnsureUi();
            _visible = true;
            _awaitingLlmJudge = false;
            _lockMotionForJudge = false;
            _allowLlm = allowLlm;
            _awaySeconds = 0f;
            _hasViewingReport = false;
            _pendingRequestId = requestId;
            ResolveTarget();
            SnapToTarget();
            bool viewing = IsUserViewingDisplay4();
            ReportViewingIfChanged(viewing);
            // Freeze only when the user is on Display 4 for HITL; otherwise keep sim live
            // and TickAwayAutoJudge fires Ask LLM immediately (no motion interrupt).
            SetReviewFrozen(viewing);
            if (!viewing)
            {
                ReleaseMotorGate();
            }
            if (_panelRoot != null)
            {
                _panelRoot.SetActive(true);
            }

            if (_title != null)
            {
                _title.text = viewing
                    ? $"Skill promote · {Mathf.Max(0, queueCount)} ready"
                    : $"Skill promote · {Mathf.Max(0, queueCount)} ready (auto LLM)";
            }

            if (_meta != null)
            {
                _meta.text = string.IsNullOrEmpty(skillId)
                    ? "candidate: (none)"
                    : $"id: {skillId}";
            }

            if (_detail != null)
            {
                _detail.text =
                    $"name: {name}\n" +
                    $"tags: {(string.IsNullOrEmpty(tags) ? "-" : tags)}\n" +
                    $"score: {score}   steps: {stepsCount}";
            }

            if (_nameInput != null)
            {
                string seed = !string.IsNullOrEmpty(suggestedName)
                    ? suggestedName
                    : (!string.IsNullOrEmpty(name) ? name : "");
                if (seed.StartsWith("candidate_"))
                {
                    seed = seed.Substring("candidate_".Length);
                }

                _nameInput.text = seed;
                _nameInput.ActivateInputField();
            }

            if (_askLlm != null)
            {
                _askLlm.gameObject.SetActive(allowLlm);
                _askLlm.interactable = allowLlm;
            }
        }

        public void Hide()
        {
            _visible = false;
            _awaitingLlmJudge = false;
            _lockMotionForJudge = false;
            _awaySeconds = 0f;
            _motorTestRemaining = 0f;
            if (_panelRoot != null)
            {
                _panelRoot.SetActive(false);
            }

            SetReviewFrozen(false);
            // Ask-LLM path suspends actions while _reviewFrozen is already false;
            // SetReviewFrozen(false) early-returns and would leave the fly stuck.
            ReleaseMotorGate();
        }

        /// <summary>Clear kinematic / action suspend unless profile menu still owns the gate.</summary>
        private void ReleaseMotorGate()
        {
            if (!FlyProfileMenu.IsSessionReady)
            {
                return;
            }

            SetBodiesKinematic(false);
            if (_motorTestRemaining <= 0f)
            {
                SuspendPythonActions(false);
            }
        }

        public void Bind(Transform fly)
        {
            target = fly;
            SnapToTarget();
        }

        /// <summary>EditMode helper: snap portrait framing immediately.</summary>
        public void SnapToTargetForTests()
        {
            ResolveTarget();
            SnapToTarget();
        }

        /// <summary>EditMode / UI: start a short local motor bout (also KeyCode.T).</summary>
        public void RunMotorTest()
        {
            if (_demoRecording)
            {
                return;
            }

            if (!FlyProfileMenu.IsSessionReady)
            {
                if (_hudText != null)
                {
                    _hudText.text = "Choose a fly first — then press T to test motors";
                }

                return;
            }

            ResolveMotors();
            if (_motors == null)
            {
                if (_hudText != null)
                {
                    _hudText.text = "No FlyMotorController — cannot test";
                }

                return;
            }

            // Temporarily unfreeze so the bout is visible, then freeze again.
            SetReviewFrozen(false);
            SuspendPythonActions(true);
            _motorTestRemaining = Mathf.Max(0.5f, motorTestSeconds);
            ApplyMotorTestPose(0f);

            if (_visible)
            {
                SendReply(SkillPromoteSource.Test, "");
            }
        }

        /// <summary>Father teleop: Record → WASD/arrows + Space → Stop → Python auto-promote.</summary>
        public void StartDemoRecording()
        {
            if (_demoRecording)
            {
                return;
            }

            if (!FlyProfileMenu.IsSessionReady)
            {
                if (_hudText != null)
                {
                    _hudText.text = "Choose a fly first — then Record demo (R)";
                }

                return;
            }

            ResolveMotors();
            if (_motors == null)
            {
                if (_hudText != null)
                {
                    _hudText.text = "No FlyMotorController — cannot record demo";
                }

                return;
            }

            _motorTestRemaining = 0f;
            _demoSamples.Clear();
            _demoRecording = true;
            _demoTeachHeight = 0.55f;
            _flapWasHeld = false;
            _demoRequestId = _pendingRequestId > 0
                ? _pendingRequestId
                : Mathf.Max(1, (int)(Time.realtimeSinceStartup * 1000f) & 0x7fffffff);
            SetReviewFrozen(false);
            SuspendPythonActions(true);
            if (_hudText != null)
            {
                _hudText.text = "Recording fly lesson — see Commands legend";
            }
#if UNITY_MLAGENTS
            EnsureChannel();
            if (_channel != null)
            {
                _channel.SendDemoStart(_demoRequestId);
            }
#endif
        }

        /// <summary>Stop teleop and optionally send buffered 5-d samples to Python.</summary>
        public void StopDemoRecording(bool sendSamples = true)
        {
            if (!_demoRecording)
            {
                return;
            }

            _demoRecording = false;
            if (_motors != null)
            {
                _motors.SetHighLevelCommands(0f, 0f, 0.5f, 0.5f);
                _motors.SetProboscisExtension(0f);
                _motors.SetJump(0f);
                _motors.SetDive(0f);
            }

#if UNITY_MLAGENTS
            if (sendSamples)
            {
                EnsureChannel();
                if (_channel != null)
                {
                    _channel.SendDemoStop(_demoRequestId, _demoSamples);
                }
            }
#else
            _ = sendSamples;
#endif
            _demoSamples.Clear();
            // Always hand motors back to Python so demo auto-playback can drive
            // the body (including jump). Keep the promote panel visible if open,
            // but do not re-freeze / suspend — playback needs FixedUpdate + actions.
            _demoPlaybackGrace = 4f;
            SetReviewFrozen(false);
            SuspendPythonActions(false);

            RefreshDemoButtons();
        }

        /// <summary>
        /// WASD / arrows first (reliable with UI focus); Input axes only as stick fallback.
        /// </summary>
        public static void ReadTeleopSteer(out float forward, out float turn)
        {
            forward = 0f;
            turn = 0f;
            if (Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow))
            {
                forward += 1f;
            }

            if (Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow))
            {
                forward -= 1f;
            }

            if (Input.GetKey(KeyCode.D) || Input.GetKey(KeyCode.RightArrow))
            {
                turn += 1f;
            }

            if (Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.LeftArrow))
            {
                turn -= 1f;
            }

            if (Mathf.Approximately(forward, 0f) && Mathf.Approximately(turn, 0f))
            {
                forward = Input.GetAxisRaw("Vertical");
                turn = Input.GetAxisRaw("Horizontal");
            }

            forward = Mathf.Clamp(forward, -1f, 1f);
            turn = Mathf.Clamp(turn, -1f, 1f);
        }

        private void SampleDemoTeleopInput()
        {
            ResolveMotors();
            if (_motors == null)
            {
                return;
            }

            // Name field steals letters (W/A/S/D) while focused — blur during Record.
            if (EventSystem.current != null && _nameInput != null && _nameInput.isFocused)
            {
                EventSystem.current.SetSelectedGameObject(null);
            }

            ReadTeleopSteer(out float forward, out float turn);
            bool crouch = Input.GetKey(KeyCode.LeftControl) || Input.GetKey(KeyCode.C);
            bool flap = Input.GetKey(DemoFlapKey);
            bool airborne = _motors.IsAirborne;

            // Pressing Shift while airborne re-anchors hover to *current* altitude.
            // Otherwise a leftover Shift+J / E teach height keeps seeking the sky.
            if (flap && !_flapWasHeld && airborne)
            {
                _demoTeachHeight = Mathf.Clamp(
                    _motors.HeightCommandForCurrentAltitude(),
                    0.05f,
                    DemoTeachHeightMax);
            }

            _flapWasHeld = flap;

            // E/Q adjust sticky teach height (R is Record — do not reuse).
            // Works while airborne even without Shift so Q can fly down.
            // No mouse/trackpad scroll — accidental deltas were bumping climb.
            float dt = Time.unscaledDeltaTime;
            if (Input.GetKey(DemoClimbKey))
            {
                _demoTeachHeight = Mathf.Clamp(
                    _demoTeachHeight + 0.45f * dt,
                    0.05f,
                    DemoTeachHeightMax);
            }
            else if (Input.GetKey(DemoDescendKey))
            {
                _demoTeachHeight = Mathf.Clamp(
                    _demoTeachHeight - 0.55f * dt,
                    0.05f,
                    DemoTeachHeightMax);
            }
            else if (airborne && !flap)
            {
                // Release Shift → drift down toward a landing plane (Q/K still faster).
                _demoTeachHeight = Mathf.MoveTowards(_demoTeachHeight, 0.32f, 0.25f * dt);
            }

            float height;
            if (crouch && !airborne && !flap)
            {
                height = 0.22f;
            }
            else if (flap || airborne)
            {
                // Airborne keeps teach height so Q can descend without holding Shift.
                height = Mathf.Max(0.05f, _demoTeachHeight);
            }
            else
            {
                height = 0.55f;
            }

            float frequency;
            if (flap)
            {
                frequency = 0.9f;
            }
            else if (airborne)
            {
                // Glide: constant mid flap below landLiftThreshold — no plane-seek climb.
                frequency = 0.5f;
            }
            else if (Mathf.Abs(forward) > 0.05f || Mathf.Abs(turn) > 0.05f)
            {
                frequency = 0.85f;
            }
            else
            {
                frequency = 0.45f;
            }

            // K held or post-tap suppress: cut lift below land threshold so Shift cannot
            // re-arm plane-seek and cancel the fall.
            bool diveHeld = Input.GetKey(DemoDiveKey);
            bool diveSuppress = diveHeld || Time.unscaledTime < _diveFlapSuppressUntil;
            if (diveSuppress && (airborne || flap))
            {
                _demoTeachHeight = Mathf.MoveTowards(_demoTeachHeight, 0.18f, 2.5f * dt);
                height = Mathf.Min(height, _demoTeachHeight);
                frequency = 0.35f;
            }

            _teleopForward = forward;
            _teleopTurn = turn;
            _teleopHeight = height;
            _teleopFrequency = frequency;
            _teleopProboscis = Input.GetKey(KeyCode.Space) ? 1f : 0f;
            // Edge must be latched in Update — FixedUpdate often misses GetKeyDown.
            if (Input.GetKeyDown(DemoJumpKey))
            {
                _teleopJumpPulse = true;
                // Shift+J: each press steps sticky teach height to a higher flight plane.
                if (flap)
                {
                    _demoTeachHeight = Mathf.Clamp(_demoTeachHeight + 0.2f, 0.05f, DemoTeachHeightMax);
                    _teleopHeight = _demoTeachHeight;
                }
            }

            // K = fall: slam plane down, cut flap, hard dive pulse (even while Shift held).
            if (Input.GetKeyDown(DemoDiveKey))
            {
                _diveFlapSuppressUntil = Time.unscaledTime + 0.55f;
                float currentPlane = airborne
                    ? _motors.HeightCommandForCurrentAltitude()
                    : _demoTeachHeight;
                _demoTeachHeight = Mathf.Clamp(
                    Mathf.Min(_demoTeachHeight, currentPlane, 0.22f),
                    0.05f,
                    DemoTeachHeightMax);
                _teleopHeight = _demoTeachHeight;
                _teleopFrequency = 0.35f;
                if (airborne || flap)
                {
                    _teleopDivePulse = true;
                    // Latch immediately so script-order cannot wipe the pulse before Tick.
                    _motors.SetDive(1f);
                }

                if (_hudText != null)
                {
                    _hudText.text = airborne
                        ? "Dive / fall"
                        : "Dive — take off (J) first";
                }
            }

            // Same sticky latch for J (script-order race with motor FixedUpdate).
            if (_teleopJumpPulse)
            {
                _motors.SetJump(1f);
            }
        }

        private void ApplyDemoTeleop()
        {
            ResolveMotors();
            if (_motors == null)
            {
                StopDemoRecording(sendSamples: false);
                return;
            }

            float forward = _teleopForward;
            float turn = _teleopTurn;
            float height = _teleopHeight;
            float frequency = _teleopFrequency;
            float proboscis = _teleopProboscis;
            // Sticky pulses: set 1 when latched, never force 0 here. Motor Tick clears
            // after consuming. Forcing 0 every FixedUpdate lost K/J when the motor
            // script ran before this display (Unity default order).
            float jumpSample = 0f;
            if (_teleopJumpPulse)
            {
                _motors.SetJump(1f);
                jumpSample = 1f;
                _teleopJumpPulse = false;
            }

            if (_teleopDivePulse)
            {
                _motors.SetDive(1f);
                _teleopDivePulse = false;
            }

            _motors.SetHighLevelCommands(forward, turn, height, frequency);
            _motors.SetProboscisExtension(proboscis);

            int maxSamples = Mathf.Max(8, demoMaxSamples);
            if (_demoSamples.Count / DemoGoalDim >= maxSamples)
            {
                StopDemoRecording(sendSamples: true);
                return;
            }

            // Descend is captured via height/frequency; jump channel stays takeoff-only.
            _demoSamples.Add(forward);
            _demoSamples.Add(turn);
            _demoSamples.Add(height);
            _demoSamples.Add(frequency);
            _demoSamples.Add(proboscis);
            _demoSamples.Add(jumpSample);
        }

        private void OnDemoAck()
        {
#if UNITY_MLAGENTS
            if (_channel == null)
            {
                return;
            }

            _lastDemoAckName = _channel.LastDemoAckName ?? "";
            if (_hudText != null && _channel.LastDemoAckOk && !string.IsNullOrEmpty(_lastDemoAckName))
            {
                _hudText.text = $"Demo promoted → {_lastDemoAckName}";
            }
#endif
        }

        private void RefreshDemoButtons()
        {
            if (_recordDemo != null)
            {
                _recordDemo.interactable = !_demoRecording;
            }

            if (_stopDemo != null)
            {
                _stopDemo.interactable = _demoRecording;
            }
        }

        private void SetReviewFrozen(bool freeze)
        {
            if (freeze == _reviewFrozen)
            {
                if (freeze)
                {
                    SnapToTarget();
                    ZeroVelocities();
                }

                return;
            }

            _reviewFrozen = freeze;
            if (freeze)
            {
                if (Time.timeScale > 0.0001f)
                {
                    _savedTimeScale = Time.timeScale;
                }

                Time.timeScale = 0f;
                SetBodiesKinematic(true);
                ZeroVelocities();
                SuspendPythonActions(true);
                SnapToTarget();
            }
            else
            {
                // Keep frozen if the profile menu still owns the gate.
                if (!FlyProfileMenu.IsSessionReady)
                {
                    _reviewFrozen = true;
                    return;
                }

                Time.timeScale = _savedTimeScale > 0f ? _savedTimeScale : 1f;
                SetBodiesKinematic(false);
                if (_motorTestRemaining <= 0f && !_demoRecording)
                {
                    SuspendPythonActions(false);
                }
            }
        }

        private void SetBodiesKinematic(bool kinematic)
        {
            var bodies = FindObjectsByType<Rigidbody>();
            for (int i = 0; i < bodies.Length; i++)
            {
                if (bodies[i] == null)
                {
                    continue;
                }

                bodies[i].isKinematic = kinematic;
            }
        }

        private void ZeroVelocities()
        {
            var bodies = FindObjectsByType<Rigidbody>();
            for (int i = 0; i < bodies.Length; i++)
            {
                if (bodies[i] == null)
                {
                    continue;
                }

                bodies[i].linearVelocity = Vector3.zero;
                bodies[i].angularVelocity = Vector3.zero;
            }

            if (_motors != null)
            {
                _motors.SetHighLevelCommands(0f, 0f, 0.5f, 0.5f);
                _motors.SetProboscisExtension(0f);
            }
        }

        private static void SuspendPythonActions(bool suspend)
        {
#if UNITY_MLAGENTS
            var agents = FindObjectsByType<FlyAgent>();
            for (int i = 0; i < agents.Length; i++)
            {
                if (agents[i] != null)
                {
                    agents[i].SetActionsSuspended(suspend);
                }
            }
#else
            _ = suspend;
#endif
        }

        private void SubmitAccept()
        {
            string name = _nameInput != null ? _nameInput.text : "";
            SendReply(SkillPromoteSource.Accept, name);
        }

        private void SubmitAskLlm(bool lockMotion = true)
        {
            if (_awaitingLlmJudge)
            {
                return;
            }

            string name = _nameInput != null ? _nameInput.text : "";
            SendReply(SkillPromoteSource.AskLlm, name);
            BeginAwaitingLlmJudge(lockMotion);
        }

        /// <summary>EditMode: mirror Ask LLM click (thaw clock, keep panel).</summary>
        public void SubmitAskLlmForTests()
        {
            SubmitAskLlm(lockMotion: true);
        }

        /// <summary>
        /// timeScale=0 stops FixedUpdate, so ML-Agents never flushes SideChannel
        /// replies. Thaw the clock for Ask LLM. When <paramref name="lockMotion"/> is
        /// true (HITL on Display 4), keep the fly kinematic until Hide/Show.
        /// Away auto-judge passes false so walking continues.
        /// </summary>
        private void BeginAwaitingLlmJudge(bool lockMotion)
        {
            _awaitingLlmJudge = true;
            _lockMotionForJudge = lockMotion;
            if (_title != null)
            {
                _title.text = lockMotion ? "Ask LLM judging…" : "Away → Ask LLM judging…";
            }

            if (_askLlm != null)
            {
                _askLlm.interactable = false;
            }

            // Thaw the clock so SideChannels flush.
            _reviewFrozen = false;
            if (Time.timeScale <= 0.0001f)
            {
                Time.timeScale = _savedTimeScale > 0f ? _savedTimeScale : 1f;
            }

            if (lockMotion)
            {
                SetBodiesKinematic(true);
                ZeroVelocities();
                SuspendPythonActions(true);
                SnapToTarget();
            }
            else
            {
                ReleaseMotorGate();
            }
        }

        private void SubmitRefuse()
        {
            SendReply(SkillPromoteSource.Refuse, "");
        }

        private void SubmitTest()
        {
            RunMotorTest();
        }

        private void SendReply(int source, string name)
        {
#if UNITY_MLAGENTS
            EnsureChannel();
            if (_channel != null)
            {
                _channel.SendReply(_pendingRequestId, source, name ?? "");
            }
#endif
            // Stay visible until Python HIDE / next SHOW (non-blocking queue).
            if (source == SkillPromoteSource.Refuse || source == SkillPromoteSource.Accept)
            {
                // Brief hide; Python will SHOW next candidate or HIDE when empty.
                Hide();
            }
        }

        private void ResolveMotors()
        {
            if (_motors != null)
            {
                return;
            }

            if (target != null)
            {
                _motors = target.GetComponentInChildren<FlyMotorController>();
            }

            if (_motors == null)
            {
                _motors = FindAnyObjectByType<FlyMotorController>();
            }
        }

        private void TickMotorTest(float dt)
        {
            if (_motorTestRemaining <= 0f)
            {
                return;
            }

            ResolveMotors();
            if (_motors == null)
            {
                _motorTestRemaining = 0f;
                return;
            }

            float elapsed = motorTestSeconds - _motorTestRemaining;
            ApplyMotorTestPose(elapsed);
            _motorTestRemaining -= Mathf.Max(0f, dt);
            if (_motorTestRemaining <= 0f)
            {
                _motors.SetHighLevelCommands(0f, 0f, 0.5f, 0.5f);
                _motors.SetProboscisExtension(0f);
                // Back to frozen centered review if the promote panel is still open.
                if (_visible)
                {
                    SetReviewFrozen(true);
                }
                else
                {
                    SuspendPythonActions(false);
                }
            }
        }

        private void ApplyMotorTestPose(float elapsed)
        {
            if (_motors == null)
            {
                return;
            }

            // Visible spin + step bout so Display 4 shows legs/body moving.
            float turn = Mathf.Sin(elapsed * 4f) * 0.85f;
            float forward = 0.35f + 0.25f * Mathf.Sin(elapsed * 6f);
            _motors.SetHighLevelCommands(forward, turn, 0.55f, 0.85f);
            _motors.SetProboscisExtension(elapsed < 1.2f ? 0.7f : 0f);
        }

        private void RefreshHud()
        {
            if (_hudText == null)
            {
                return;
            }

            string track = target != null
                ? $"fly centered · {target.name}"
                : "no fly target — waiting…";
            string freeze = _reviewFrozen && _motorTestRemaining <= 0f && !_demoRecording
                ? " · FROZEN"
                : "";
            string demo = _demoRecording
                ? $" · RECORDING demo n={DemoSampleCount}"
                : "";
            string judge = _awaitingLlmJudge
                ? (_lockMotionForJudge ? " · LLM JUDGING" : " · AUTO LLM")
                : "";
            string away = !_awaitingLlmJudge && _visible && !IsUserViewingDisplay4()
                ? (autoJudgeAwaySeconds <= 0f
                    ? " · AWAY auto-LLM"
                    : $" · AWAY auto-LLM {Mathf.Max(0f, autoJudgeAwaySeconds - _awaySeconds):0.0}s")
                : "";
            string test = _motorTestRemaining > 0f
                ? $" · TEST {_motorTestRemaining:0.0}s"
                : "";
            string ack = !_demoRecording && !string.IsNullOrEmpty(_lastDemoAckName)
                ? $" · last demo={_lastDemoAckName}"
                : "";
            _hudText.text = $"Display 4 · {track}{freeze}{demo}{judge}{away}{test}{ack}";
            if (_legendText != null && string.IsNullOrEmpty(_legendText.text))
            {
                _legendText.text = CommandLegendText;
            }
        }

        private void ResolveTarget()
        {
            // Unity "fake null" for destroyed refs still fails == null in some paths.
            if (target != null)
            {
                return;
            }

            var body = FindAnyObjectByType<FlyBodyController>();
            if (body != null)
            {
                target = body.transform;
            }
        }

        private void TryActivateDisplay4()
        {
            if (!activateDisplay4 || _displayActivated)
            {
                return;
            }

            // Editor Game view can show Display 4 without a physical monitor.
            // Activate() only when a real multi-display device is present.
            if (Display.displays.Length > TargetDisplayIndex)
            {
                try
                {
                    Display.displays[TargetDisplayIndex].Activate();
                }
                catch (System.Exception)
                {
                    // Ignore — targetDisplay still drives the Game view tab.
                }
            }

            _displayActivated = true;
        }

        private void SnapToTarget()
        {
            if (target == null || Camera == null)
            {
                return;
            }

            transform.position = DesiredPosition();
            transform.rotation = DesiredRotation();
        }

        private void Follow(float dt)
        {
            float t = 1f - Mathf.Exp(-Mathf.Max(0.01f, positionLerp) * Mathf.Max(0f, dt));
            transform.position = Vector3.Lerp(transform.position, DesiredPosition(), t);
            transform.rotation = Quaternion.Slerp(transform.rotation, DesiredRotation(), t);
        }

        private Transform FramingRoot()
        {
            if (target == null)
            {
                return null;
            }

            // Prefer the physics root so jump/locomotion Y is the body, not a leg mesh.
            var body = target.GetComponentInParent<FlyBodyController>()
                ?? target.GetComponent<FlyBodyController>()
                ?? target.GetComponentInChildren<FlyBodyController>();
            if (body != null && body.RootBody != null)
            {
                return body.RootBody.transform;
            }

            return target;
        }

        private Vector3 FlyCenter()
        {
            Transform root = FramingRoot();
            if (root == null)
            {
                return Vector3.zero;
            }

            // Fixed local look-at on the body — never use animated mesh bounds
            // (legs/gait pull the portrait down off center).
            return root.TransformPoint(lookAtOffset);
        }

        /// <summary>EditMode helper: stable body-frame center (ignores path LineRenderers).</summary>
        public static bool TryBodyMeshCenter(Transform root, out Vector3 center)
        {
            center = default;
            if (root == null)
            {
                return false;
            }

            // Kept for tests / callers; framing itself uses FramingRoot + lookAtOffset.
            center = root.TransformPoint(new Vector3(0f, 0.012f, 0f));
            return true;
        }

        private Vector3 DesiredPosition()
        {
            Transform root = FramingRoot();
            if (root == null)
            {
                return transform.position;
            }

            // Same pattern as FlyFollowCamera: locked local offset in body space.
            Vector3 offset = localOffset;
            if (Mathf.Abs(offset.z) < 0.05f)
            {
                offset.z = -0.14f;
            }

            if (offset.y < 0.02f)
            {
                offset.y = 0.035f;
            }

            return root.TransformPoint(offset);
        }

        private Quaternion DesiredRotation()
        {
            Vector3 lookAt = FlyCenter();
            Vector3 forward = lookAt - transform.position;
            if (forward.sqrMagnitude < 1e-8f)
            {
                Transform root = FramingRoot();
                forward = root != null ? root.forward : Vector3.forward;
            }

            return Quaternion.LookRotation(forward.normalized, Vector3.up);
        }

        private static void EnsureEventSystem()
        {
            if (EventSystem.current != null)
            {
                return;
            }

            var go = new GameObject("EventSystem");
            go.AddComponent<EventSystem>();
            go.AddComponent<StandaloneInputModule>();
        }

        private void EnsureUi()
        {
            if (_canvas != null && _panelRoot != null && _hudRoot != null && _legendRoot != null)
            {
                _canvas.targetDisplay = TargetDisplayIndex;
                return;
            }

            var root = new GameObject("SkillPromoteCanvas");
            root.transform.SetParent(transform, false);
            _canvas = root.AddComponent<Canvas>();
            _canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            _canvas.targetDisplay = TargetDisplayIndex;
            _canvas.sortingOrder = 100;
            var scaler = root.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1280f, 720f);
            root.AddComponent<GraphicRaycaster>();

            // Always-on HUD so Display 4 shows tracking status + Test hint.
            _hudRoot = new GameObject("Hud");
            _hudRoot.transform.SetParent(root.transform, false);
            var hudBg = _hudRoot.AddComponent<Image>();
            hudBg.color = new Color(0.05f, 0.06f, 0.08f, 0.65f);
            var hudRt = hudBg.rectTransform;
            hudRt.anchorMin = new Vector2(0.04f, 0.9f);
            hudRt.anchorMax = new Vector2(0.96f, 0.98f);
            hudRt.offsetMin = Vector2.zero;
            hudRt.offsetMax = Vector2.zero;
            _hudText = CreateText(_hudRoot.transform, "HudText", 16, FontStyle.Bold, TextAnchor.MiddleLeft);
            var hudTextRt = _hudText.rectTransform;
            hudTextRt.anchorMin = Vector2.zero;
            hudTextRt.anchorMax = Vector2.one;
            hudTextRt.offsetMin = new Vector2(12f, 0f);
            hudTextRt.offsetMax = new Vector2(-220f, 0f);
            _hudText.text = "Display 4 · fly centered";

            _recordDemo = CreateButton(
                _hudRoot.transform, "RecordDemo", "Record (R)", new Vector2(0.72f, 0.15f), new Vector2(0.86f, 0.85f));
            _recordDemo.onClick.AddListener(StartDemoRecording);
            _stopDemo = CreateButton(
                _hudRoot.transform, "StopDemo", "Stop", new Vector2(0.87f, 0.15f), new Vector2(0.99f, 0.85f));
            _stopDemo.onClick.AddListener(() => StopDemoRecording(sendSamples: true));
            RefreshDemoButtons();

            // Left-side command legend (always visible on Display 4).
            _legendRoot = new GameObject("CommandLegend");
            _legendRoot.transform.SetParent(root.transform, false);
            var legendBg = _legendRoot.AddComponent<Image>();
            legendBg.color = new Color(0.05f, 0.06f, 0.08f, 0.72f);
            var legendRt = legendBg.rectTransform;
            legendRt.anchorMin = new Vector2(0.02f, 0.42f);
            legendRt.anchorMax = new Vector2(0.30f, 0.88f);
            legendRt.offsetMin = Vector2.zero;
            legendRt.offsetMax = Vector2.zero;
            _legendText = CreateText(
                _legendRoot.transform, "LegendText", 14, FontStyle.Normal, TextAnchor.UpperLeft);
            _legendText.color = textColor;
            _legendText.horizontalOverflow = HorizontalWrapMode.Wrap;
            _legendText.verticalOverflow = VerticalWrapMode.Overflow;
            var legendTextRt = _legendText.rectTransform;
            legendTextRt.anchorMin = Vector2.zero;
            legendTextRt.anchorMax = Vector2.one;
            legendTextRt.offsetMin = new Vector2(10f, 8f);
            legendTextRt.offsetMax = new Vector2(-10f, -8f);
            _legendText.text = CommandLegendText;

            // Bottom panel; upper ~55% stays clear so the centered fly stays visible.
            _panelRoot = new GameObject("PromotePanel");
            _panelRoot.transform.SetParent(root.transform, false);
            var panelImage = _panelRoot.AddComponent<Image>();
            panelImage.color = panelColor;
            var panelRt = panelImage.rectTransform;
            panelRt.anchorMin = new Vector2(0.04f, 0.02f);
            panelRt.anchorMax = new Vector2(0.96f, 0.38f);
            panelRt.offsetMin = Vector2.zero;
            panelRt.offsetMax = Vector2.zero;

            _title = CreateText(_panelRoot.transform, "Title", 20, FontStyle.Bold, TextAnchor.UpperLeft);
            PlaceText(_title, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(14f, -10f), new Vector2(-14f, 30f));

            _meta = CreateText(_panelRoot.transform, "Meta", 14, FontStyle.Italic, TextAnchor.UpperLeft);
            _meta.color = accentColor;
            PlaceText(_meta, new Vector2(0f, 1f), new Vector2(1f, 1f), new Vector2(14f, -40f), new Vector2(-14f, 22f));

            _detail = CreateText(_panelRoot.transform, "Detail", 15, FontStyle.Normal, TextAnchor.UpperLeft);
            PlaceText(_detail, new Vector2(0f, 0.48f), new Vector2(1f, 1f), new Vector2(14f, -68f), new Vector2(-14f, -4f));
            _detail.horizontalOverflow = HorizontalWrapMode.Wrap;
            _detail.verticalOverflow = VerticalWrapMode.Overflow;

            var inputGo = new GameObject("NameInput");
            inputGo.transform.SetParent(_panelRoot.transform, false);
            var inputBg = inputGo.AddComponent<Image>();
            inputBg.color = new Color(0.04f, 0.05f, 0.07f, 1f);
            var inputRt = inputBg.rectTransform;
            inputRt.anchorMin = new Vector2(0f, 0.22f);
            inputRt.anchorMax = new Vector2(1f, 0.42f);
            inputRt.offsetMin = new Vector2(14f, 0f);
            inputRt.offsetMax = new Vector2(-14f, 0f);

            var textGo = new GameObject("Text");
            textGo.transform.SetParent(inputGo.transform, false);
            var inputText = textGo.AddComponent<Text>();
            StyleText(inputText, 16, FontStyle.Normal);
            inputText.supportRichText = false;
            inputText.alignment = TextAnchor.MiddleLeft;
            var textRt = inputText.rectTransform;
            textRt.anchorMin = Vector2.zero;
            textRt.anchorMax = Vector2.one;
            textRt.offsetMin = new Vector2(10f, 4f);
            textRt.offsetMax = new Vector2(-10f, -4f);

            var placeholderGo = new GameObject("Placeholder");
            placeholderGo.transform.SetParent(inputGo.transform, false);
            var placeholder = placeholderGo.AddComponent<Text>();
            StyleText(placeholder, 16, FontStyle.Italic);
            placeholder.color = new Color(textColor.r, textColor.g, textColor.b, 0.45f);
            placeholder.text = "Name this skill (required to Accept)…";
            placeholder.alignment = TextAnchor.MiddleLeft;
            var phRt = placeholder.rectTransform;
            phRt.anchorMin = Vector2.zero;
            phRt.anchorMax = Vector2.one;
            phRt.offsetMin = new Vector2(10f, 4f);
            phRt.offsetMax = new Vector2(-10f, -4f);

            _nameInput = inputGo.AddComponent<InputField>();
            _nameInput.textComponent = inputText;
            _nameInput.placeholder = placeholder;
            _nameInput.lineType = InputField.LineType.SingleLine;

            _accept = CreateButton(_panelRoot.transform, "Accept", "Accept", new Vector2(0.02f, 0.04f), new Vector2(0.20f, 0.18f));
            _accept.onClick.AddListener(SubmitAccept);

            _test = CreateButton(_panelRoot.transform, "Test", "Test (T)", new Vector2(0.21f, 0.04f), new Vector2(0.38f, 0.18f));
            _test.onClick.AddListener(SubmitTest);

            // Panel mirrors HUD Record/Stop so Father teleop is next to HITL actions.
            var panelRecord = CreateButton(
                _panelRoot.transform, "PanelRecord", "Record", new Vector2(0.39f, 0.04f), new Vector2(0.54f, 0.18f));
            panelRecord.onClick.AddListener(StartDemoRecording);
            var panelStop = CreateButton(
                _panelRoot.transform, "PanelStop", "Stop", new Vector2(0.55f, 0.04f), new Vector2(0.68f, 0.18f));
            panelStop.onClick.AddListener(() => StopDemoRecording(sendSamples: true));

            _askLlm = CreateButton(_panelRoot.transform, "AskLlm", "Ask LLM", new Vector2(0.69f, 0.04f), new Vector2(0.84f, 0.18f));
            _askLlm.onClick.AddListener(() => SubmitAskLlm(lockMotion: true));

            _refuse = CreateButton(_panelRoot.transform, "Refuse", "Refuse", new Vector2(0.85f, 0.04f), new Vector2(0.98f, 0.18f));
            _refuse.onClick.AddListener(SubmitRefuse);
        }


        private Text CreateText(Transform parent, string name, int size, FontStyle style, TextAnchor align)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var text = go.AddComponent<Text>();
            StyleText(text, size, style);
            text.alignment = align;
            text.raycastTarget = false;
            return text;
        }

        private void StyleText(Text text, int size, FontStyle style)
        {
            text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            if (text.font == null)
            {
                text.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
            }

            text.fontSize = size;
            text.fontStyle = style;
            text.color = textColor;
            text.supportRichText = false;
        }

        private static void PlaceText(Text text, Vector2 anchorMin, Vector2 anchorMax, Vector2 anchoredPos, Vector2 size)
        {
            var rt = text.rectTransform;
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.pivot = new Vector2(0.5f, 1f);
            rt.anchoredPosition = anchoredPos;
            rt.sizeDelta = size;
        }

        private Button CreateButton(Transform parent, string name, string label, Vector2 anchorMin, Vector2 anchorMax)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var image = go.AddComponent<Image>();
            image.color = new Color(0.18f, 0.3f, 0.22f, 1f);
            var rt = image.rectTransform;
            rt.anchorMin = anchorMin;
            rt.anchorMax = anchorMax;
            rt.offsetMin = Vector2.zero;
            rt.offsetMax = Vector2.zero;

            var button = go.AddComponent<Button>();
            var text = CreateText(go.transform, "Label", 16, FontStyle.Bold, TextAnchor.MiddleCenter);
            var textRt = text.rectTransform;
            textRt.anchorMin = Vector2.zero;
            textRt.anchorMax = Vector2.one;
            textRt.offsetMin = Vector2.zero;
            textRt.offsetMax = Vector2.zero;
            text.text = label;
            text.raycastTarget = false;
            return button;
        }

        public static void Place(Camera cam, float fov = 50f)
        {
            if (cam == null)
            {
                return;
            }

            cam.enabled = true;
            cam.tag = "Untagged";
            cam.targetDisplay = TargetDisplayIndex;
            cam.clearFlags = RenderSettings.skybox != null ? CameraClearFlags.Skybox : CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.1f, 0.12f, 0.14f);
            cam.fieldOfView = fov;
            // Avoid ultra-small near clips — they can blank the Game view on Metal.
            cam.nearClipPlane = 0.01f;
            cam.farClipPlane = Mathf.Max(OutsideWorldLayout.ViewDistance, 20f);
            cam.depth = 55f;
            cam.cullingMask = ChamberWallHider.OverviewCullingMask;
            cam.targetTexture = null;
        }

        public static bool IsPromoteCamera(Camera cam)
        {
            if (cam == null)
            {
                return false;
            }

            return cam.GetComponent<SkillPromoteDisplay>() != null || cam.gameObject.name == ObjectName;
        }
    }

    internal static class SkillPromoteSource
    {
        public const int Accept = 0;
        public const int AskLlm = 1;
        public const int Refuse = 2;
        public const int Test = 3;
    }
}
