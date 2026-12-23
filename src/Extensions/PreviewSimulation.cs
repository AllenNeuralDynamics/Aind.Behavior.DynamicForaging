using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Reactive.Concurrency;
using System.Reactive.Disposables;
using System.Reactive.Linq;
using System.Reactive.Subjects;
using AindDynamicForagingDataSchema;
using AllenNeuralDynamics.AindBehaviorServices.DataTypes;
using AllenNeuralDynamics.AindManipulator;
using Bonsai;
using Bonsai.Spinnaker;
using Newtonsoft.Json.Linq;
using OpenCV.Net;

namespace AllenNeuralDynamics.DynamicForaging.Preview
{
    /// <summary>
    /// Synthetic task, lick and camera data for previewing the visualizers without hardware
    /// (see VisualizersPreview.bonsai). Not used by the task.
    /// </summary>
    /// <remarks>
    /// One clock drives everything, so trials, licks, events and frames stay consistent. Each
    /// member is a hot stream; select it with MemberSelector and flatten it with Merge.
    /// </remarks>
    public sealed class PreviewSimulation : IDisposable
    {
        const double TickSeconds = 0.01;
        const double StartDelaySeconds = 2;
        const int BlockLength = 20;
        const double RewardMilliliters = 0.002;

        readonly CompositeDisposable disposables = new CompositeDisposable();
        readonly Random random = new Random(1);
        readonly Subject<int> trialIndex = new Subject<int>();
        readonly Subject<Trial> trials = new Subject<Trial>();
        readonly Subject<TrialOutcome> outcomes = new Subject<TrialOutcome>();
        readonly Subject<TrialMetrics> metrics = new Subject<TrialMetrics>();
        readonly Subject<SoftwareEvent> softwareEvents = new Subject<SoftwareEvent>();
        readonly Subject<Bonsai.Harp.Timestamped<bool>> licks = new Subject<Bonsai.Harp.Timestamped<bool>>();
        readonly Subject<bool> rewards = new Subject<bool>();

        // Trial state, used by the clock thread only.
        enum Phase { Iti, Quiescence, Response, Consumption }
        Phase phase = Phase.Iti;
        double nextTransition = StartDelaySeconds;
        int index = -1;
        double bias;
        int responses;
        double earnedWater;
        Trial trial;
        bool? choice;

        public PreviewSimulation(int cameraWidth, int cameraHeight)
        {
            var scheduler = new EventLoopScheduler();
            var clock = Observable.Interval(TimeSpan.FromSeconds(TickSeconds), scheduler)
                .Select(i => (i + 1) * TickSeconds).Publish();
            HarpTimestamp = clock;
            TriggeredCameras = Cameras(clock, new[] { "BodyCamera", "SideCamera" }, cameraWidth, cameraHeight);
            disposables.Add(clock.Subscribe(Advance));
            disposables.Add(clock.Connect());
            disposables.Add(scheduler);
        }

        public IObservable<double> HarpTimestamp { get; private set; }
        public IObservable<int> TrialIndex { get { return trialIndex; } }
        public IObservable<Trial> Trials { get { return trials; } }
        public IObservable<TrialOutcome> Outcomes { get { return outcomes; } }
        public IObservable<TrialMetrics> Metrics { get { return metrics; } }
        public IObservable<SoftwareEvent> SoftwareEvents { get { return softwareEvents; } }
        public IObservable<Bonsai.Harp.Timestamped<bool>> IsRightLick { get { return licks; } }
        public IObservable<bool> IsRightReward { get { return rewards; } }
        public IObservable<IGroupedObservable<string, Bonsai.Harp.Timestamped<SpinnakerDataFrame>>> TriggeredCameras { get; private set; }

        public void Dispose()
        {
            disposables.Dispose();
        }

        void Advance(double t)
        {
            // Lick bouts at the chosen port while consuming; rare spontaneous licks otherwise.
            var bout = phase == Phase.Consumption && choice.HasValue;
            if (random.NextDouble() < (bout ? 0.07 : 0.002))
            {
                licks.OnNext(Bonsai.Harp.Timestamped.Create(bout ? choice.Value : random.Next(2) == 0, t));
            }

            if (t < nextTransition) return;
            switch (phase)
            {
                case Phase.Iti:
                    StartTrial(t);
                    Enter(Phase.Quiescence, "QuiescentPeriod", t, 0.5);
                    break;
                case Phase.Quiescence:
                    Enter(Phase.Response, "ResponsePeriod", t, 0.3 + 0.5 * random.NextDouble());
                    break;
                case Phase.Response:
                    Respond(t);
                    Enter(Phase.Consumption, "RewardConsumptionPeriod", t, 1.0);
                    break;
                case Phase.Consumption:
                    EndTrial();
                    Enter(Phase.Iti, "ItiPeriod", t, 0.5 + random.NextDouble());
                    break;
            }
        }

        void Enter(Phase next, string eventName, double t, double duration)
        {
            phase = next;
            nextTransition = t + duration;
            Emit(eventName, t, duration);
        }

        void StartTrial(double t)
        {
            index++;
            var rightBlock = index / BlockLength % 2 == 0;
            trial = new Trial
            {
                PRewardRight = rightBlock ? 0.8 : 0.2,
                PRewardLeft = rightBlock ? 0.2 : 0.8,
                IsAutoRewardRight = index % 10 == 9 ? (bool?)rightBlock : null,
                LickspoutOffsetDelta = index % 15 == 14 ? (rightBlock ? 0.05 : -0.05) : 0,
                Metadata = new Metadata
                {
                    PRewardRight = rightBlock ? 0.8 : 0.2,
                    PRewardLeft = rightBlock ? 0.2 : 0.8,
                    Extra = SessionProgress(t)
                }
            };
            trialIndex.OnNext(index);
            trials.OnNext(trial);
        }

        // Same JSON shape as BlockBasedTrialMetadata in the trial generators.
        JObject SessionProgress(double t)
        {
            return new JObject
            {
                { "time_elapsed", t / 60 },
                { "time_remaining", Math.Max(0, 75 - t / 60) },
                { "current_trial", index },
                { "responses", responses },
                { "ignored", index - responses },
                { "earned_water", earnedWater },
                { "total_water", earnedWater },
                { "foraging_efficiency", index == 0 ? 0 : Math.Min(1, earnedWater / (0.8 * RewardMilliliters * index)) },
                { "is_autowater", false }
            };
        }

        void Respond(double t)
        {
            var ignored = random.NextDouble() < 0.1;
            choice = ignored ? null : (bool?)(random.NextDouble() < trial.PRewardRight);
            if (!choice.HasValue) return;
            responses++;
            licks.OnNext(Bonsai.Harp.Timestamped.Create(choice.Value, t));
            Emit("DeliverSecondaryReinforcer", t, choice.Value);
        }

        void EndTrial()
        {
            var isRewarded = choice.HasValue && random.NextDouble() < (choice.Value ? trial.PRewardRight : trial.PRewardLeft);
            if (isRewarded)
            {
                earnedWater += RewardMilliliters;
                rewards.OnNext(choice.Value);
            }
            if (choice.HasValue) bias += 0.1 * ((choice.Value ? 1 : -1) - bias);
            outcomes.OnNext(new TrialOutcome { Trial = trial, IsRightChoice = choice, IsRewarded = isRewarded });
            metrics.OnNext(new TrialMetrics { Bias = bias });
        }

        void Emit(string name, double t, object data)
        {
            softwareEvents.OnNext(new SoftwareEvent { Name = name, Timestamp = t, Data = data });
        }

        // Camera groups replay, so a visualizer that subscribes late still finds them.
        IObservable<IGroupedObservable<string, Bonsai.Harp.Timestamped<SpinnakerDataFrame>>> Cameras(
            IObservable<double> clock, string[] names, int width, int height)
        {
            var groups = new ReplaySubject<IGroupedObservable<string, Bonsai.Harp.Timestamped<SpinnakerDataFrame>>>();
            for (int k = 0; k < names.Length; k++)
            {
                var seed = k;
                var frames = clock.Where((t, i) => i % 3 == 0)
                    .Select((t, i) => Bonsai.Harp.Timestamped.Create(new SpinnakerDataFrame(SyntheticFrame(width, height, seed, i), null), t))
                    .Publish();
                disposables.Add(frames.Connect());
                groups.OnNext(new CameraGroup(names[k], frames));
            }
            return groups;
        }

        // A scrolling gradient with a moving saturated disc and an underexposed corner (bottom left).
        static IplImage SyntheticFrame(int width, int height, int seed, int frame)
        {
            var image = new IplImage(new OpenCV.Net.Size(width, height), IplDepth.U8, 1);
            var row = new IplImage(new OpenCV.Net.Size(width, 1), IplDepth.U8, 1);
            for (int x = 0; x < width; x++) row[0, x] = new Scalar(60 + (x * 120 / width + frame + seed * 60) % 120);
            CV.Repeat(row, image);
            var center = new Point(
                (int)(width / 2 + Math.Cos(frame * 0.05 + seed) * width / 4),
                (int)(height / 2 + Math.Sin(frame * 0.05 + seed) * height / 4));
            CV.Circle(image, center, height / 8, Scalar.All(255), -1);
            CV.Rectangle(image, new Point(0, height - height / 6), new Point(width / 6, height - 1), Scalar.All(0), -1);
            return image;
        }

        sealed class CameraGroup : IGroupedObservable<string, Bonsai.Harp.Timestamped<SpinnakerDataFrame>>
        {
            readonly IObservable<Bonsai.Harp.Timestamped<SpinnakerDataFrame>> source;

            public CameraGroup(string key, IObservable<Bonsai.Harp.Timestamped<SpinnakerDataFrame>> source)
            {
                Key = key;
                this.source = source;
            }

            public string Key { get; private set; }

            public IDisposable Subscribe(IObserver<Bonsai.Harp.Timestamped<SpinnakerDataFrame>> observer)
            {
                return source.Subscribe(observer);
            }
        }
    }

    [Combinator]
    [WorkflowElementCategory(ElementCategory.Source)]
    [Description("Creates synthetic task, lick and camera streams for previewing the visualizers without hardware.")]
    public class CreatePreviewSimulation
    {
        int cameraWidth = 720;
        [Description("The width of the synthetic camera frames.")]
        public int CameraWidth
        {
            get { return cameraWidth; }
            set { cameraWidth = value; }
        }

        int cameraHeight = 540;
        [Description("The height of the synthetic camera frames.")]
        public int CameraHeight
        {
            get { return cameraHeight; }
            set { cameraHeight = value; }
        }

        public IObservable<PreviewSimulation> Process()
        {
            return Observable.Using(
                () => new PreviewSimulation(CameraWidth, CameraHeight),
                simulation => Observable.Return(simulation).Concat(Observable.Never<PreviewSimulation>()));
        }
    }

    [Combinator]
    [WorkflowElementCategory(ElementCategory.Transform)]
    [Description("Simulates a manipulator that applies relative moves instantly and emits its position.")]
    public class PreviewManipulator
    {
        public IObservable<ManipulatorPosition> Process(IObservable<ManipulatorPosition> moveBy)
        {
            return Observable.Defer(() =>
            {
                var initial = new ManipulatorPosition { X = 10, Y1 = 5, Y2 = 5, Z = 2 };
                return moveBy.Scan(initial, (p, d) => new ManipulatorPosition
                {
                    X = p.X + d.X,
                    Y1 = p.Y1 + d.Y1,
                    Y2 = p.Y2 + d.Y2,
                    Z = p.Z + d.Z
                }).StartWith(initial);
            });
        }
    }
}
