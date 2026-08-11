"""Driver I2C pour l'AD5933 (analyseur d'impédance, Analog Devices).

Registres et codes de commande vérifiés contre la datasheet officielle
(Table "Register Map", registres 0x80-0x97) et contre l'implémentation de
référence open-source mjmeli/arduino-ad5933, qui reproduit fidèlement le
protocole I2C décrit par Analog Devices.

Ne contient que l'accès matériel : configuration, déclenchement d'une
mesure, lecture brute real/imaginary et conversion en impédance à l'aide
d'un facteur de gain de calibration. La logique d'expérience (quand
mesurer, quel pot, etc.) vit dans session.py.

AVERTISSEMENT : ce driver n'a pas encore été validé sur matériel réel.
Avant de faire confiance aux mesures, vérifier au moins une fois avec un
oscilloscope/multimètre et une résistance de référence connue.
"""

import math
import struct
import time

import smbus2

# --- Adresse I2C par défaut (config.yaml -> ad5933.i2c_addr) ---
DEFAULT_I2C_ADDR = 0x0D

# --- Registres de contrôle ---
CTRL_REG1 = 0x80  # Control Register, octet haut (D15-D8) : commande + gain/range
CTRL_REG2 = 0x81  # Control Register, octet bas (D7-D0) : bit de reset (D4)

# --- Registre de fréquence de départ (24 bits, 3 octets) ---
START_FREQ_1 = 0x82
START_FREQ_2 = 0x83
START_FREQ_3 = 0x84

# --- Registre d'incrément de fréquence (24 bits, 3 octets) ---
INC_FREQ_1 = 0x85
INC_FREQ_2 = 0x86
INC_FREQ_3 = 0x87

# --- Nombre d'incréments (9 bits utiles : D8-D0, max 511) ---
NUM_INC_1 = 0x88  # bit D8 (MSB) dans le bit 0 de cet octet
NUM_INC_2 = 0x89  # D7-D0 (LSB)

# --- Nombre de cycles de stabilisation avant chaque mesure ---
NUM_SCYCLES_1 = 0x8A  # bits 2-1 = multiplicateur, bit 0 = D8 (MSB du compte)
NUM_SCYCLES_2 = 0x8B  # D7-D0 (LSB du compte)

# --- Registre de statut ---
STATUS_REG = 0x8F

# --- Données de sortie ---
TEMP_DATA_1 = 0x92
TEMP_DATA_2 = 0x93
REAL_DATA_1 = 0x94
REAL_DATA_2 = 0x95
IMAG_DATA_1 = 0x96
IMAG_DATA_2 = 0x97

# --- Pointeur d'adresse (utilisé pour positionner le pointeur interne
#     avant toute lecture ; les écritures adressent le registre directement) ---
ADDR_PTR = 0xB0

# --- Codes de commande (bits D15-D12 de CTRL_REG1, octet haut) ---
CTRL_NO_OPERATION = 0x00
CTRL_INIT_START_FREQ = 0x10
CTRL_START_FREQ_SWEEP = 0x20
CTRL_INCREMENT_FREQ = 0x30
CTRL_REPEAT_FREQ = 0x40
CTRL_MEASURE_TEMP = 0x90
CTRL_POWER_DOWN_MODE = 0xA0
CTRL_STANDBY_MODE = 0xB0

# --- Bit de reset (écrit dans CTRL_REG2, pas CTRL_REG1) ---
CTRL_RESET = 0x10

# --- Gain du PGA (bit 0 du nibble bas de CTRL_REG1) ---
PGA_GAIN_X1 = 0x01
PGA_GAIN_X5 = 0x00

# --- Plage de tension d'excitation (bits 2-1 du nibble bas de CTRL_REG1) ---
OUTPUT_RANGE_2000MV = 0x00  # ~2 Vp-p (Range 1)
OUTPUT_RANGE_200MV = 0x06  # ~200 mVp-p (Range 2)
OUTPUT_RANGE_400MV = 0x04  # ~400 mVp-p (Range 3)
OUTPUT_RANGE_1000MV = 0x02  # ~1 Vp-p (Range 4)

# --- Multiplicateur du nombre de cycles de stabilisation ---
SETTLE_MULT_1X = 0x00
SETTLE_MULT_2X = 0x02
SETTLE_MULT_4X = 0x06

# --- Bits du registre de statut ---
STATUS_TEMP_VALID = 0x01
STATUS_DATA_VALID = 0x02
STATUS_SWEEP_DONE = 0x04

# --- Horloge interne nominale (utilisée pour convertir Hz -> code registre) ---
INTERNAL_CLOCK_HZ = 16_776_000


class AD5933Error(IOError):
    """Erreur de communication ou de protocole avec la puce AD5933."""


class AD5933:
    """Pilote la puce AD5933 sur le bus I2C du Raspberry Pi."""

    def __init__(
        self,
        i2c_addr=DEFAULT_I2C_ADDR,
        bus_num=1,
        pga_gain=PGA_GAIN_X1,
        output_range=OUTPUT_RANGE_2000MV,
        clock_hz=INTERNAL_CLOCK_HZ,
    ):
        """Ouvre le bus I2C et vérifie que la puce répond à i2c_addr.

        pga_gain / output_range fixent le nibble bas de CTRL_REG1, préservé
        à chaque envoi de commande (voir _send_command).
        """
        self.i2c_addr = i2c_addr
        self.pga_gain = pga_gain
        self.output_range = output_range
        self.clock_hz = clock_hz

        self.start_freq_hz = None
        self.freq_increment_hz = 0
        self.num_increments = 0

        self.gain_factor = None
        self.phase_offset_rad = 0.0

        try:
            self.bus = smbus2.SMBus(bus_num)
        except FileNotFoundError as exc:
            raise AD5933Error(f"Bus I2C {bus_num} introuvable : {exc}") from exc

        self._check_present()

    # ------------------------------------------------------------------
    # Accès bas niveau
    # ------------------------------------------------------------------

    def _check_present(self):
        """Lève AD5933Error si la puce ne répond pas à i2c_addr."""
        try:
            self._read_byte(STATUS_REG)
        except OSError as exc:
            raise AD5933Error(
                f"AD5933 introuvable sur le bus I2C à l'adresse {hex(self.i2c_addr)} : {exc}"
            ) from exc

    def _write_byte(self, reg, value):
        try:
            self.bus.write_byte_data(self.i2c_addr, reg, value)
        except OSError as exc:
            raise AD5933Error(f"Échec d'écriture I2C sur le registre {hex(reg)} : {exc}") from exc

    def _set_pointer(self, reg):
        try:
            self.bus.write_byte_data(self.i2c_addr, ADDR_PTR, reg)
        except OSError as exc:
            raise AD5933Error(f"Échec de positionnement du pointeur sur {hex(reg)} : {exc}") from exc

    def _read_byte(self, reg):
        self._set_pointer(reg)
        try:
            return self.bus.read_byte(self.i2c_addr)
        except OSError as exc:
            raise AD5933Error(f"Échec de lecture I2C du registre {hex(reg)} : {exc}") from exc

    def _read_block(self, reg, length):
        """Positionne le pointeur sur reg puis lit `length` octets consécutifs.

        L'AD5933 incrémente son pointeur interne à chaque octet lu, donc une
        lecture brute multi-octets après un seul positionnement du pointeur
        suffit (pas besoin des commandes I2C "block read" 0xA0/0xA1).
        """
        self._set_pointer(reg)
        try:
            msg = smbus2.i2c_msg.read(self.i2c_addr, length)
            self.bus.i2c_rdwr(msg)
            return list(msg)
        except OSError as exc:
            raise AD5933Error(f"Échec de lecture bloc I2C à partir de {hex(reg)} : {exc}") from exc

    def _send_command(self, command):
        """Écrit `command` dans le nibble haut de CTRL_REG1 en préservant gain/range."""
        current = self._read_byte(CTRL_REG1)
        low_nibble = current & 0x0F
        self._write_byte(CTRL_REG1, command | low_nibble)

    def _wait_status(self, mask, timeout_s=2.0, poll_interval_s=0.01):
        """Attend que le bit `mask` du registre de statut soit positionné."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status = self._read_byte(STATUS_REG)
            if status & mask:
                return status
            time.sleep(poll_interval_s)
        raise AD5933Error(
            f"Timeout en attendant le bit de statut {hex(mask)} (dernier statut lu : {hex(status)})"
        )

    def close(self):
        """Libère le bus I2C."""
        self.bus.close()

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def reset(self):
        """Remet la puce dans un état connu (bit reset de CTRL_REG2)."""
        self._write_byte(CTRL_REG2, CTRL_RESET)

    def standby(self):
        """Place la puce en mode standby (entre deux mesures)."""
        self._send_command(CTRL_STANDBY_MODE)

    def power_down(self):
        """Place la puce en mode power-down (fin d'utilisation)."""
        self._send_command(CTRL_POWER_DOWN_MODE)

    def _freq_to_code(self, freq_hz):
        """Convertit une fréquence (Hz) en code 24 bits pour les registres de fréquence.

        Formule datasheet : code = round(freq_hz * 2^27 / (clock_hz / 4))
        """
        code = round(freq_hz * (2**27) / (self.clock_hz / 4))
        if not 0 <= code <= 0xFFFFFF:
            raise ValueError(f"Fréquence hors plage pour l'horloge {self.clock_hz} Hz : {freq_hz} Hz")
        return code

    def _write_freq_register(self, base_reg, freq_hz):
        code = self._freq_to_code(freq_hz)
        b2 = (code >> 16) & 0xFF
        b1 = (code >> 8) & 0xFF
        b0 = code & 0xFF
        self._write_byte(base_reg, b2)
        self._write_byte(base_reg + 1, b1)
        self._write_byte(base_reg + 2, b0)

    def _write_num_increments(self, num_increments):
        if not 0 <= num_increments <= 511:
            raise ValueError("num_increments doit être compris entre 0 et 511")
        hb = (num_increments >> 8) & 0x01
        lb = num_increments & 0xFF
        self._write_byte(NUM_INC_1, hb)
        self._write_byte(NUM_INC_2, lb)

    def _write_settling_cycles(self, cycles, multiplier=1):
        if not 1 <= cycles <= 511:
            raise ValueError("settling_cycles doit être compris entre 1 et 511")
        mult_bits = {1: SETTLE_MULT_1X, 2: SETTLE_MULT_2X, 4: SETTLE_MULT_4X}.get(multiplier)
        if mult_bits is None:
            raise ValueError("multiplier doit être 1, 2 ou 4")
        hb = mult_bits | ((cycles >> 8) & 0x01)
        lb = cycles & 0xFF
        self._write_byte(NUM_SCYCLES_1, hb)
        self._write_byte(NUM_SCYCLES_2, lb)

    def _apply_gain_range(self):
        """Écrit gain PGA + plage d'excitation dans le nibble bas de CTRL_REG1."""
        low_nibble = self.pga_gain | self.output_range
        self._write_byte(CTRL_REG1, CTRL_NO_OPERATION | low_nibble)

    def configure(self, start_freq_hz, freq_increment_hz=0, num_increments=0, settling_cycles=15, settling_multiplier=1):
        """Programme fréquence de départ, incrément, nombre de points et stabilisation.

        Pour une mesure à fréquence unique : freq_increment_hz=0, num_increments=0.
        """
        self.start_freq_hz = start_freq_hz
        self.freq_increment_hz = freq_increment_hz
        self.num_increments = num_increments

        self._apply_gain_range()
        self._write_freq_register(START_FREQ_1, start_freq_hz)
        self._write_freq_register(INC_FREQ_1, freq_increment_hz)
        self._write_num_increments(num_increments)
        self._write_settling_cycles(settling_cycles, settling_multiplier)

    # ------------------------------------------------------------------
    # Mesure
    # ------------------------------------------------------------------

    def _read_real_imag(self):
        """Attend une mesure valide puis lit les registres real/imaginary (int16 signés)."""
        self._wait_status(STATUS_DATA_VALID)
        real_bytes = bytes(self._read_block(REAL_DATA_1, 2))
        imag_bytes = bytes(self._read_block(IMAG_DATA_1, 2))
        (real,) = struct.unpack(">h", real_bytes)
        (imag,) = struct.unpack(">h", imag_bytes)
        return real, imag

    def _start_single_point(self):
        """Séquence standby -> init fréquence de départ -> déclenche la 1ère mesure."""
        self.standby()
        self._send_command(CTRL_INIT_START_FREQ)
        time.sleep(0.01)  # laisse le temps aux cycles de stabilisation de s'écouler
        self._send_command(CTRL_START_FREQ_SWEEP)

    def measure_raw(self, freq_hz, settling_cycles=15, settling_multiplier=1):
        """Mesure brute (real, imag) à une fréquence unique, sans passer par le gain factor."""
        self.configure(freq_hz, freq_increment_hz=0, num_increments=0,
                        settling_cycles=settling_cycles, settling_multiplier=settling_multiplier)
        self._start_single_point()
        real, imag = self._read_real_imag()
        self.standby()
        return real, imag

    def calibrate(self, r_ref, freq_hz=None, settling_cycles=15, settling_multiplier=1):
        """Calibre le gain factor et l'offset de phase avec une résistance connue r_ref (ohms).

        À exécuter avec une résistance de précision branchée à la place du
        pot avant toute session de mesure. Une résistance pure a une phase
        nominale de 0°, donc la phase mesurée ici est prise comme l'offset
        de phase du système (câblage + électronique) à soustraire ensuite.

        freq_hz : fréquence de calibration (par défaut, la fréquence de
        départ déjà configurée). Le gain factor varie avec la fréquence :
        pour un balayage large, calibrer à plusieurs points serait plus
        précis, mais un point unique suffit pour une mesure à fréquence fixe.
        """
        freq = freq_hz if freq_hz is not None else self.start_freq_hz
        if freq is None:
            raise ValueError("Aucune fréquence de calibration fournie ni configurée")

        real, imag = self.measure_raw(freq, settling_cycles, settling_multiplier)
        magnitude_cal = math.hypot(real, imag)
        if magnitude_cal == 0:
            raise AD5933Error("Magnitude nulle pendant la calibration : vérifier le câblage / r_ref")

        self.gain_factor = (1.0 / r_ref) / magnitude_cal
        self.phase_offset_rad = math.atan2(imag, real)
        return self.gain_factor, self.phase_offset_rad

    def measure_impedance(self, freq_hz, settling_cycles=15, settling_multiplier=1):
        """Mesure l'impédance (magnitude en ohms, phase en radians) à freq_hz.

        Nécessite d'avoir appelé calibrate() au préalable.
        """
        if self.gain_factor is None:
            raise AD5933Error("calibrate() doit être appelé avant measure_impedance()")

        real, imag = self.measure_raw(freq_hz, settling_cycles, settling_multiplier)
        magnitude = math.hypot(real, imag)
        impedance = 1.0 / (magnitude * self.gain_factor) if magnitude else float("inf")
        phase = math.atan2(imag, real) - self.phase_offset_rad
        return impedance, phase

    def sweep(self, start_freq_hz, freq_increment_hz, num_increments, settling_cycles=15, settling_multiplier=1):
        """Balayage de fréquence : yield (freq_hz, impedance_ohms, phase_rad) pour chaque point.

        Nécessite d'avoir appelé calibrate() au préalable (gain factor
        supposé constant sur la plage balayée).
        """
        if self.gain_factor is None:
            raise AD5933Error("calibrate() doit être appelé avant sweep()")

        self.configure(start_freq_hz, freq_increment_hz, num_increments, settling_cycles, settling_multiplier)
        self._start_single_point()

        freq = start_freq_hz
        for i in range(num_increments + 1):
            real, imag = self._read_real_imag()
            magnitude = math.hypot(real, imag)
            impedance = 1.0 / (magnitude * self.gain_factor) if magnitude else float("inf")
            phase = math.atan2(imag, real) - self.phase_offset_rad
            yield freq, impedance, phase

            if i < num_increments:
                self._send_command(CTRL_INCREMENT_FREQ)
                freq += freq_increment_hz

        self._wait_status(STATUS_SWEEP_DONE, timeout_s=0.5)
        self.standby()


if __name__ == "__main__":
    # Mesure de test : calibration avec une résistance de référence connue,
    # puis mesure à la même fréquence (devrait redonner ~r_ref).
    R_REF_OHMS = 1000.0
    TEST_FREQ_HZ = 30_000

    ad5933 = AD5933()
    ad5933.reset()

    print(f"Calibration avec r_ref={R_REF_OHMS} ohms à {TEST_FREQ_HZ} Hz...")
    gain_factor, phase_offset = ad5933.calibrate(R_REF_OHMS, TEST_FREQ_HZ)
    print(f"  gain_factor={gain_factor:.6e}, phase_offset={math.degrees(phase_offset):.2f} deg")

    print("Mesure de contrôle sur la même résistance...")
    impedance, phase = ad5933.measure_impedance(TEST_FREQ_HZ)
    print(f"  |Z|={impedance:.2f} ohms, phase={math.degrees(phase):.2f} deg")
