import type { PetProfileInput, TwinArchetypeMatch } from "./types";

export interface SamplePhotoScenario {
  id: string;
  label: string;
  labelBm: string;
  src: string;
  defaultPet: PetProfileInput;
  note: string;
}

export const SAMPLE_SCENARIOS: SamplePhotoScenario[] = [
  {
    id: "shelter-dim",
    label: "Dim Shelter Kennel Dog",
    labelBm: "Anjing Pusat Perlindungan (Cahaya Malap)",
    src: "/samples/shelter-dim.jpg",
    note: "Underexposed indoor shelter shot — tests Exposure Rescue + Urgent Triage.",
    defaultPet: {
      name: "Biscuit",
      species: "dog",
      ageMonths: 28,
      breed1: 307,
      breed2: 0,
      gender: 1,
      color1: 2,
      color2: 7,
      color3: 0,
      maturitySize: 2,
      furLength: 1,
      vaccinated: 2,
      dewormed: 2,
      sterilized: 2,
      health: 1,
      quantity: 1,
      feeRm: 0,
      stateId: 41324, // Melaka (58.4% long-stay rate!)
      photoAmt: 1,
      videoAmt: 0,
      description:
        "Shy rescued boy kept at Melaka shelter. Needs patience and warm foster home.",
    },
  },
  {
    id: "black-cat",
    label: "Black Cat on Tiled Floor",
    labelBm: "Kucing Hitam di Atas Lantai Jubin",
    src: "/samples/black-cat.jpg",
    note: "Tests Black Coat Bias mitigation + shadow rescue + Studio Glow.",
    defaultPet: {
      name: "Kopi",
      species: "cat",
      ageMonths: 14,
      breed1: 266,
      breed2: 0,
      gender: 2,
      color1: 1,
      color2: 0,
      color3: 0,
      maturitySize: 2,
      furLength: 1,
      vaccinated: 1,
      dewormed: 1,
      sterilized: 1,
      health: 1,
      quantity: 1,
      feeRm: 50,
      stateId: 41332, // Negeri Sembilan
      photoAmt: 2,
      videoAmt: 0,
      description:
        "Sweet sleek black girl, litter trained and calm indoors. WhatsApp 012-3344556.",
    },
  },
  {
    id: "ginger-cat",
    label: "Ginger Window Tabby",
    labelBm: "Kucing Oren Tepi Tingkap",
    src: "/samples/ginger-cat.jpg",
    note: "Natural Malaysian sunlight portrait — high Pawpularity baseline.",
    defaultPet: {
      name: "Oyen",
      species: "cat",
      ageMonths: 8,
      breed1: 266,
      breed2: 0,
      gender: 1,
      color1: 2,
      color2: 7,
      color3: 0,
      maturitySize: 2,
      furLength: 1,
      vaccinated: 1,
      dewormed: 1,
      sterilized: 1,
      health: 1,
      quantity: 1,
      feeRm: 0,
      stateId: 41326, // Selangor
      photoAmt: 5,
      videoAmt: 1,
      description:
        "Manja ginger tabby who loves sunbathing and greets visitors gently. Litter trained! WhatsApp 017-8899001.",
    },
  },
  {
    id: "porch-dog",
    label: "Porch Compound Dog",
    labelBm: "Anjing Halaman Rumah",
    src: "/samples/porch-dog.jpg",
    note: "Outdoor Malaysian porch candid — tests Golden Crop & Crisp Fur.",
    defaultPet: {
      name: "Milo",
      species: "dog",
      ageMonths: 18,
      breed1: 307,
      breed2: 0,
      gender: 1,
      color1: 2,
      color2: 5,
      color3: 0,
      maturitySize: 3,
      furLength: 1,
      vaccinated: 1,
      dewormed: 1,
      sterilized: 2,
      health: 1,
      quantity: 1,
      feeRm: 80,
      stateId: 41336, // Johor
      photoAmt: 2,
      videoAmt: 0,
      description:
        "Friendly guard & family companion rescued near Taman Molek. Good with kids.",
    },
  },
  {
    id: "senior-cat",
    label: "Senior Grey & White Cat",
    labelBm: "Kucing Senior Kelabu & Putih",
    src: "/samples/senior-cat.jpg",
    note: "Senior animal (>60m) — demonstrates high age wait risk + vet support fit.",
    defaultPet: {
      name: "Atok",
      species: "cat",
      ageMonths: 78,
      breed1: 266,
      breed2: 0,
      gender: 1,
      color1: 4,
      color2: 7,
      color3: 0,
      maturitySize: 2,
      furLength: 2,
      vaccinated: 1,
      dewormed: 1,
      sterilized: 1,
      health: 2,
      quantity: 1,
      feeRm: 0,
      stateId: 41327, // Penang
      photoAmt: 2,
      videoAmt: 0,
      description:
        "Calm 6.5yo senior gentleman surrendered after owner moved. Quiet indoor companion.",
    },
  },
  {
    id: "tropical-puppy",
    label: "Mixed Kampung Puppy",
    labelBm: "Anak Anjing Kampung",
    src: "/samples/tropical-puppy.jpg",
    note: "Puppy (<=3m) — illustrates Age-Sterilization confounding note!",
    defaultPet: {
      name: "Kaya",
      species: "dog",
      ageMonths: 3,
      breed1: 307,
      breed2: 0,
      gender: 2,
      color1: 2,
      color2: 5,
      color3: 0,
      maturitySize: 2,
      furLength: 1,
      vaccinated: 3,
      dewormed: 1,
      sterilized: 2,
      health: 1,
      quantity: 1,
      feeRm: 0,
      stateId: 41401, // Kuala Lumpur
      photoAmt: 4,
      videoAmt: 0,
      description:
        "Playful 3-month puppy rescued with siblings in Cheras. Ready for first vaccine & loving home!",
    },
  },
];

export interface TwinIndexCluster {
  clusterId: number;
  archetypeName: string;
  species: "dog" | "cat";
  breedLabel: string;
  stateName: string;
  ageBand: string;
  coatSummary: string;
  cohortAdoptedUnder30dPct: number;
  cohortLongStayPct: number;
  winningTip: string;
  centroid64: number[];
}

export function findTopShelterTwins(
  embedding64: number[],
  predictedSpecies: "dog" | "cat",
  twins: TwinIndexCluster[],
  topK = 3
): TwinArchetypeMatch[] {
  if (!twins.length || !embedding64.length) {
    return [
      {
        clusterId: 1,
        archetypeName: "Kopi-01",
        species: predictedSpecies,
        breedLabel: predictedSpecies === "dog" ? "Mixed Breed" : "Domestic Short Hair",
        stateName: "Selangor",
        ageBand: "Young Adult (1-3y)",
        coatSummary: "Daylight coat | avg 3.4 photos",
        similarity: 0.78,
        cohortAdoptedUnder30dPct: 54.2,
        cohortLongStayPct: 24.1,
        winningTip:
          "Pair 4+ clear daylight photos with a WhatsApp viewing number to lift <30d adoption.",
      },
    ];
  }

  const sameSpecies = twins.filter((t) => t.species === predictedSpecies);
  const pool = sameSpecies.length >= topK ? sameSpecies : twins;

  const scored = pool.map((t) => {
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < Math.min(embedding64.length, t.centroid64.length); i++) {
      dot += embedding64[i] * t.centroid64[i];
      na += embedding64[i] * embedding64[i];
      nb += t.centroid64[i] * t.centroid64[i];
    }
    const sim = na > 1e-8 && nb > 1e-8 ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
    return { t, sim };
  });

  scored.sort((a, b) => b.sim - a.sim);
  return scored.slice(0, topK).map(({ t, sim }) => ({
    clusterId: t.clusterId,
    archetypeName: t.archetypeName,
    species: t.species,
    breedLabel: t.breedLabel,
    stateName: t.stateName,
    ageBand: t.ageBand,
    coatSummary: t.coatSummary,
    similarity: Number(Math.max(0.1, Math.min(0.99, sim)).toFixed(3)),
    cohortAdoptedUnder30dPct: t.cohortAdoptedUnder30dPct,
    cohortLongStayPct: t.cohortLongStayPct,
    winningTip: t.winningTip,
  }));
}
