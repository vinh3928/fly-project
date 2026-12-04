using FlySimulation.Fly.Body;
using FlySimulation.Fly.Motors;
using NUnit.Framework;
using UnityEngine;

namespace FlySimulation.Tests.EditMode
{
    public sealed class FlyWingsTests
    {
        [Test]
        public void EnsureWings_CreatesLeftAndRightMeshes()
        {
            var go = new GameObject("wing_fly");
            try
            {
                var motors = go.AddComponent<FlyMotorController>();
                var wings = go.AddComponent<FlyWings>();
                wings.Bind(motors);
                wings.EnsureWings();

                Assert.IsNotNull(wings.LeftPivot);
                Assert.IsNotNull(wings.RightPivot);
                Assert.IsNotNull(wings.LeftPivot.Find("Mesh"));
                Assert.IsNotNull(wings.RightPivot.Find("Mesh"));
                Assert.IsNotNull(go.transform.Find(FlyWings.MountName));
            }
            finally
            {
                Object.DestroyImmediate(go);
            }
        }

        [Test]
        public void Tick_AirborneFlap_ChangesWingPose()
        {
            using var fx = new LocomotionFixture();
            var wings = fx.Fly.AddComponent<FlyWings>();
            wings.Bind(fx.Motors);
            wings.EnsureWings();

            Quaternion restLeft = wings.LeftPivot.localRotation;
            fx.Motors.SetHighLevelCommands(0f, 0f, 0.65f, 0.9f);
            fx.Motors.SetJump(1f);
            fx.Motors.Tick(0.02f);
            Assert.IsTrue(fx.Motors.IsAirborne);

            for (int i = 0; i < 10; i++)
            {
                wings.Tick(0.02f);
            }

            Assert.AreNotEqual(restLeft, wings.LeftPivot.localRotation, "wings should flap while airborne");
        }
    }
}
