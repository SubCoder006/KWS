export default function About({ arch }: { arch?: string }) {
  return (
    <section className="card about">
      <h2>About</h2>
      <p>
        <strong>KWS</strong> stands for <em>keyword spotting</em>: recognising short spoken commands, the same idea behind
        voice controls on smart speakers. Press the mic, say one word, and a neural network tells you what it heard.
      </p>
      <ol className="flow">
        <li>
          <b>Record</b>
          <span>2 s from your mic</span>
        </li>
        <li>
          <b>Features</b>
          <span>MFCC sound fingerprint</span>
        </li>
        <li>
          <b>Neural net</b>
          <span>{arch ? arch.toUpperCase() : "CNN"} picks 1 of 12</span>
        </li>
        <li>
          <b>Result</b>
          <span>word + confidence</span>
        </li>
      </ol>
      <p className="small">
        Trained on Google&apos;s Speech Commands dataset: 10 command words, plus <em>silence</em> and <em>unknown word</em>.
      </p>
    </section>
  );
}
